//! The runtime. An idle agent is a database row and a transcript file, with nothing in memory.
//! Mail wakes it: a task loads the transcript, runs model calls and tools until nothing awaits
//! an answer, then drops everything and exits.

use crate::agent::{AgentRecord, AgentSpec, AgentState, Entry, Image, Item, Observation, Usage};
use crate::machine::{Direct, Machine, MachineSpec};
use crate::provider::{Completion, Progress, Provider, Request, ToolSpec};
use crate::store::{Store, Transcript};
use crate::tools::{Mailbox, Reply, Tool, ToolContext, ToolOutput};
use anyhow::{Context, Result, bail};
#[cfg(target_os = "linux")]
use erissandbox::{Host, Sandboxes};
use futures_util::future::BoxFuture;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, Semaphore, broadcast};
use tokio_util::sync::CancellationToken;

/// Configures a [`Harness`]; start one with [`Harness::builder`].
pub struct HarnessBuilder {
    #[cfg(target_os = "linux")]
    host: Option<Host>,
    dir: PathBuf,
    transcripts: Option<PathBuf>,
    #[cfg(target_os = "linux")]
    sandbox_dir: Option<PathBuf>,
    providers: HashMap<String, Arc<dyn Provider>>,
    tools: HashMap<String, Arc<dyn Tool>>,
    recipients: HashMap<String, Arc<dyn Recipient>>,
    max_turns: usize,
    #[cfg(target_os = "linux")]
    idle_grace: Duration,
}

/// Someone outside the harness that agents can message by name, such as the user. Replies
/// come back through [`Harness::send`] with that name as the sender.
pub trait Recipient: Send + Sync {
    fn deliver(&self, from: &str, text: &str) -> Result<()>;
}

impl HarnessBuilder {
    /// Enables sandboxed agents. Requires [`erissandbox::bootstrap`] at the start of
    /// `main`. Without it the harness runs only direct agents and needs no setup at all.
    #[cfg(target_os = "linux")]
    pub fn sandboxes(mut self, host: &Host) -> Self {
        self.host = Some(host.clone());
        self
    }

    /// Where transcripts live, one `<agent>/transcript.jsonl` each. Defaults to
    /// `<dir>/transcripts`. Bind this into sandboxes to let agents read each other.
    pub fn transcripts(mut self, dir: impl Into<PathBuf>) -> Self {
        self.transcripts = Some(dir.into());
        self
    }

    /// Where sandboxes keep their filesystems. Defaults to `<dir>/sandboxes`.
    #[cfg(target_os = "linux")]
    pub fn sandbox_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.sandbox_dir = Some(dir.into());
        self
    }

    /// Registers a provider under the name agent specs use for it.
    pub fn provider(mut self, name: &str, provider: Arc<dyn Provider>) -> Self {
        self.providers.insert(name.to_owned(), provider);
        self
    }

    /// Registers a tool under its own name.
    pub fn tool(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.insert(tool.name().to_owned(), tool);
        self
    }

    pub fn tools(self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        tools.into_iter().fold(self, Self::tool)
    }

    /// Mail agents send to `name` goes to `recipient` instead of an inbox.
    pub fn recipient(mut self, name: &str, recipient: Arc<dyn Recipient>) -> Self {
        self.recipients.insert(name.to_owned(), recipient);
        self
    }

    /// Turns that may run at once; further woken agents wait for a slot. Defaults to 1024.
    pub fn max_concurrent_turns(mut self, turns: usize) -> Self {
        self.max_turns = turns;
        self
    }

    /// How long an agent's sandbox stays live after its last command. Defaults to 10 seconds.
    #[cfg(target_os = "linux")]
    pub fn idle_grace(mut self, grace: Duration) -> Self {
        self.idle_grace = grace;
        self
    }

    /// Opens the store and resumes every agent that was mid-turn or had unheld mail.
    pub async fn open(self) -> Result<Arc<Harness>> {
        let transcripts = self.transcripts.unwrap_or_else(|| self.dir.join("transcripts"));
        let store = Store::open(&self.dir.join("harness.db"), &transcripts)?;
        #[cfg(target_os = "linux")]
        let sandboxes = match &self.host {
            Some(host) => Some(
                Sandboxes::new(host, self.sandbox_dir.unwrap_or_else(|| self.dir.join("sandboxes")))?
                    .idle_grace(self.idle_grace),
            ),
            None => None,
        };
        let (observations, _) = broadcast::channel(4096);
        let harness = Arc::new_cyclic(|this| Harness {
            #[cfg(target_os = "linux")]
            host: self.host.clone(),
            mailbox: Arc::new(Inboxes(this.clone())),
            store,
            #[cfg(target_os = "linux")]
            sandboxes,
            providers: self.providers,
            tools: self.tools,
            recipients: self.recipients,
            waiting: Mutex::default(),
            turns: Arc::new(Semaphore::new(self.max_turns)),
            running: Mutex::default(),
            removing: Mutex::default(),
            observations,
            closing: CancellationToken::new(),
            runtime: tokio::runtime::Handle::current(),
        });
        for agent in harness.store.unfinished()? {
            harness.wake(&agent);
        }
        Ok(harness)
    }
}

/// An agent's turn task, from waking until it settles.
struct Run {
    /// Cancelled by an interrupt, a removal, or shutdown.
    cancel: CancellationToken,
    task: Option<tokio::task::JoinHandle<()>>,
}

/// Runs agents: stores them, delivers their mail, and runs their turns.
pub struct Harness {
    store: Store,
    #[cfg(target_os = "linux")]
    host: Option<Host>,
    #[cfg(target_os = "linux")]
    sandboxes: Option<Sandboxes>,
    providers: HashMap<String, Arc<dyn Provider>>,
    tools: HashMap<String, Arc<dyn Tool>>,
    recipients: HashMap<String, Arc<dyn Recipient>>,
    /// Agents blocked in a wait for a reply, signalled when their mail arrives.
    waiting: Mutex<HashMap<String, Arc<Notify>>>,
    /// Slots for turns running at once.
    turns: Arc<Semaphore>,
    running: Mutex<HashMap<String, Run>>,
    /// Agents being removed: they take no mail and start no turn.
    removing: Mutex<HashSet<String>>,
    observations: broadcast::Sender<Observation>,
    closing: CancellationToken,
    /// Captured at open so agents can be woken from any thread.
    runtime: tokio::runtime::Handle,
    mailbox: Arc<dyn Mailbox>,
}

/// Marks an agent as being removed until the removal ends, however it ends.
struct Removing<'a>(&'a Harness, &'a str);

impl Drop for Removing<'_> {
    fn drop(&mut self) {
        self.0.removing.lock().unwrap().remove(self.1);
    }
}

/// Tools send mail through the same path as [`Harness::send`], so queueing is identical.
struct Inboxes(std::sync::Weak<Harness>);

impl Mailbox for Inboxes {
    fn send(&self, to: &str, from: &str, text: &str) -> Result<i64> {
        self.0.upgrade().context("harness stopped")?.send(to, from, text)
    }

    fn reply<'a>(&'a self, agent: &'a str, from: &'a str, after: i64) -> BoxFuture<'a, Result<Reply>> {
        Box::pin(async move {
            let harness = self.0.upgrade().context("harness stopped")?;
            harness.await_reply(agent, from, after).await
        })
    }
}

/// Unregisters a waiting agent however its wait ends.
struct Waiting<'a>(&'a Harness, &'a str);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.waiting.lock().unwrap().remove(self.1);
    }
}

/// How a turn ended.
enum Ended {
    /// Nothing awaits an answer.
    Idle,
    Interrupted,
    /// The harness is shutting down; the agent stays as it is for the next harness to resume.
    Closing,
}

const INTERRUPTED_CALL: &str = "Tool call was interrupted before it finished.";
const RUNNING_CALL: &str = "This tool call is still running.";
const SKIPPED_CALL: &str = "Tool call skipped: the turn was interrupted.";
const SKIPPED_FOR_MAIL: &str =
    "Tool call not run: a new message arrived first. Read it, then call again if this is still needed.";
/// What asks an agent for the summary a compaction puts in place of its conversation.
pub const COMPACT: &str = "This conversation is about to be replaced by a summary you write now. \
Write that summary for yourself: the task and who gave it, what has been done, the current state, key facts, \
file paths, decisions and their reasons, open questions, and what remains to do. Include everything needed to \
continue without the conversation. Reply with the summary only.";

/// What the model sees: everything from the latest compaction on.
fn visible(entries: &[Entry]) -> &[Entry] {
    let start = entries.iter().rposition(|e| matches!(e.item, Item::Compaction { .. })).unwrap_or(0);
    &entries[start..]
}

impl Harness {
    /// A harness keeping its state in `dir`: `harness.db`, transcripts and sandboxes.
    pub fn builder(dir: impl AsRef<Path>) -> HarnessBuilder {
        HarnessBuilder {
            #[cfg(target_os = "linux")]
            host: None,
            dir: dir.as_ref().to_owned(),
            transcripts: None,
            #[cfg(target_os = "linux")]
            sandbox_dir: None,
            providers: HashMap::new(),
            tools: HashMap::new(),
            recipients: HashMap::new(),
            max_turns: 1024,
            #[cfg(target_os = "linux")]
            idle_grace: Duration::from_secs(10),
        }
    }

    /// Stores a new agent and returns its id. It does nothing until mail arrives.
    pub fn create_agent(&self, spec: AgentSpec) -> Result<String> {
        self.validate(&spec)?;
        let id = uuid::Uuid::now_v7().simple().to_string();
        self.store.create_agent(&id, &spec)?;
        Ok(id)
    }

    fn validate(&self, spec: &AgentSpec) -> Result<()> {
        if !self.providers.contains_key(&spec.provider) {
            bail!("unknown provider {}", spec.provider);
        }
        if let Some(missing) = spec.tools.iter().find(|t| !self.tools.contains_key(*t)) {
            bail!("unknown tool {missing}");
        }
        #[cfg(target_os = "linux")]
        if matches!(spec.machine, MachineSpec::Sandbox(_)) && self.sandboxes.is_none() {
            bail!("sandboxes are not enabled; open the harness with HarnessBuilder::sandboxes");
        }
        Ok(())
    }

    /// Changes an agent's spec. A running turn keeps the old one; the next turn uses this.
    pub fn update_agent(&self, id: &str, update: impl FnOnce(&mut AgentSpec)) -> Result<()> {
        let mut spec = self.agent(id)?.spec;
        update(&mut spec);
        self.validate(&spec)?;
        self.store.set_spec(id, &spec)
    }

    /// Stops the agent and deletes its record, mail, transcript and sandbox.
    pub async fn remove_agent(&self, id: &str) -> Result<()> {
        self.agent(id)?;
        let task = {
            let mut running = self.running.lock().unwrap();
            self.removing.lock().unwrap().insert(id.to_owned());
            running.get_mut(id).and_then(|run| {
                run.cancel.cancel();
                run.task.take()
            })
        };
        let _removing = Removing(self, id);
        if let Some(task) = task {
            let _ = task.await;
        }
        self.running.lock().unwrap().remove(id);
        #[cfg(target_os = "linux")]
        if let Some(sandboxes) = &self.sandboxes {
            sandboxes.destroy(id).await?;
        }
        self.store.remove_agent(id)
    }

    /// The agent's record, or an error if there is no such agent.
    pub fn agent(&self, id: &str) -> Result<AgentRecord> {
        self.store.agent(id)?.with_context(|| format!("No agent {id}"))
    }

    /// Every agent, oldest first.
    pub fn agents(&self) -> Result<Vec<AgentRecord>> {
        self.store.agents()
    }

    /// Everything the agent has seen and done, including what compaction hides from the model.
    pub fn transcript(&self, id: &str) -> Result<Vec<Entry>> {
        self.agent(id)?;
        self.store.entries(id)
    }

    /// The agent's `transcript.jsonl`, one [`Entry`] per line.
    pub fn transcript_path(&self, id: &str) -> PathBuf {
        self.store.transcript_path(id)
    }

    /// Live [`Observation`]s of every agent. A receiver that falls 4096 behind skips ahead.
    pub fn subscribe(&self) -> broadcast::Receiver<Observation> {
        self.observations.subscribe()
    }

    /// Sandboxes currently running processes.
    pub fn live_sandboxes(&self) -> usize {
        #[cfg(target_os = "linux")]
        return self.sandboxes.as_ref().map_or(0, Sandboxes::live_count);
        #[cfg(not(target_os = "linux"))]
        0
    }

    /// Queues a message for `agent` from `"user"` or another agent's id. An idle agent starts
    /// a turn; a busy one reads it at its next tool boundary. A user message releases mail held
    /// by an interrupt.
    ///
    /// Mail to a [`Recipient`]'s name goes to it instead. The result places the mail in inbox
    /// order: replies to it come after it.
    pub fn send(self: &Arc<Self>, agent: &str, from: &str, text: &str) -> Result<i64> {
        self.send_with_images(agent, from, text, Vec::new())
    }

    /// [`send`](Self::send) with images, which the model sees after the text. Recipients take
    /// text only.
    pub fn send_with_images(self: &Arc<Self>, agent: &str, from: &str, text: &str, images: Vec<Image>) -> Result<i64> {
        if let Some(recipient) = self.recipients.get(agent) {
            anyhow::ensure!(images.is_empty(), "{agent} takes text only, not images");
            // Taken first, so a reply sent during delivery still comes after it.
            let position = self.store.last_mail()?;
            recipient.deliver(from, text)?;
            self.observe(Observation::Mail { from: from.to_owned(), to: agent.to_owned() });
            return Ok(position);
        }
        let record = self.agent(agent)?;
        anyhow::ensure!(!self.removing.lock().unwrap().contains(agent), "agent {agent} is being removed");
        let id = self.store.enqueue(agent, from, text, &images)?;
        self.observe(Observation::Mail { from: from.to_owned(), to: agent.to_owned() });
        if let Some(waiting) = self.waiting.lock().unwrap().get(agent) {
            waiting.notify_waiters();
        }
        if from == "user" && record.held {
            self.store.set_held(agent, false)?;
        }
        if from == "user" || !record.held {
            self.wake(agent);
        }
        Ok(id)
    }

    /// Waits for mail to `agent` from `from` newer than `after`. `send` signals each arrival.
    async fn await_reply(&self, agent: &str, from: &str, after: i64) -> Result<Reply> {
        let notify = self.waiting.lock().unwrap().entry(agent.to_owned()).or_default().clone();
        let _waiting = Waiting(self, agent);
        loop {
            let arrived = notify.notified();
            tokio::pin!(arrived);
            arrived.as_mut().enable();
            if let Some(mail) = self.store.reply(agent, from, after)? {
                return Ok(Reply { id: mail.id, text: mail.text });
            }
            arrived.await;
        }
    }

    /// Stops the agent's current turn. Mail stays queued until the user writes again.
    pub fn interrupt(&self, agent: &str) {
        let _ = self.store.set_held(agent, true);
        if let Some(run) = self.running.lock().unwrap().get(agent) {
            run.cancel.cancel();
        }
    }

    /// Whether the agent has a turn under way, or about to begin.
    pub fn is_busy(&self, agent: &str) -> bool {
        self.running.lock().unwrap().contains_key(agent)
    }

    /// One model call off to the side of the agent's conversation, which goes on undisturbed if
    /// the agent is at work. It is given the conversation so far just as the agent's own calls
    /// are, so it reads it from the prompt cache, and then `items`. Nothing of it is kept but its
    /// usage: the caller runs the tools it calls, and passes everything said so far with the next
    /// call. Dropping it cancels it.
    pub async fn aside(
        &self,
        agent: &str,
        items: &[Item],
        progress: &(dyn Fn(Progress) + Send + Sync),
    ) -> Result<Completion> {
        let record = self.agent(agent)?;
        let setup = self.setup(agent, &record.spec)?;
        // Before the transcript, so a turn that ends in between has left its results in it.
        let unanswered = if self.is_busy(agent) { RUNNING_CALL } else { INTERRUPTED_CALL };
        // Only read: a turn may be writing it.
        let entries = self.store.entries(agent)?;
        let mut given: Vec<Item> = visible(&entries).iter().map(|entry| entry.item.clone()).collect();
        given.extend(dangling_calls(&entries).into_iter().map(|call_id| no_result(call_id, unanswered)));
        given.extend_from_slice(items);
        let completion = setup.provider.complete(setup.request(agent, &record.spec, &given), progress).await?;
        self.store.add_usage(agent, completion.usage, None)?;
        Ok(completion)
    }

    /// Adds `items` to an idle agent's conversation as if they had come up in it, such as an aside
    /// worth keeping. It starts no turn.
    pub fn extend(&self, agent: &str, items: Vec<Item>) -> Result<()> {
        // A turn starts under this lock, so none is writing the transcript too.
        let running = self.running.lock().unwrap();
        anyhow::ensure!(!running.contains_key(agent), "agent {agent} is busy");
        self.agent(agent)?;
        let mut transcript = self.store.transcript(agent)?;
        self.close_dangling_calls(agent, &mut transcript)?;
        for item in items {
            self.append(agent, &mut transcript, item, None)?;
        }
        Ok(())
    }

    /// Puts `summary` in place of an idle agent's context, as a compaction does when the context
    /// is full. The transcript keeps everything.
    pub fn compact(&self, agent: &str, summary: &str) -> Result<()> {
        // A turn starts under this lock, so none begins on the context being replaced.
        let running = self.running.lock().unwrap();
        anyhow::ensure!(!running.contains_key(agent), "agent {agent} is busy");
        self.agent(agent)?;
        let mut transcript = self.store.transcript(agent)?;
        self.append(agent, &mut transcript, Item::Compaction { summary: summary.to_owned() }, None)?;
        self.store.add_usage(agent, Usage::default(), Some(0))
    }

    /// Returns once the agent is in `state`. Idle and failed count only once its turn task has
    /// ended, so mail sent just before this call is not mistaken for already handled.
    pub async fn wait_for(&self, agent: &str, state: AgentState) {
        let mut observations = self.subscribe();
        loop {
            let running = self.running.lock().unwrap().contains_key(agent);
            let current = self.agent(agent).map(|a| a.state).ok();
            // Idle means settled: a woken agent may still show its previous state.
            if current == Some(state) && (state == AgentState::Running || !running) {
                return;
            }
            match tokio::time::timeout(Duration::from_millis(200), observations.recv()).await {
                Err(_) | Ok(Ok(_)) | Ok(Err(broadcast::error::RecvError::Lagged(_))) => {}
                Ok(Err(broadcast::error::RecvError::Closed)) => return,
            }
        }
    }

    /// Stops all turns without changing agent state, so a new harness resumes them, and
    /// stops every sandbox.
    pub async fn shutdown(&self) {
        self.closing.cancel();
        let tasks: Vec<_> = self.running.lock().unwrap().values_mut().filter_map(|r| r.task.take()).collect();
        for task in tasks {
            let _ = task.await;
        }
        #[cfg(target_os = "linux")]
        if let Some(sandboxes) = &self.sandboxes {
            sandboxes.shutdown_all().await;
        }
    }

    fn observe(&self, observation: Observation) {
        let _ = self.observations.send(observation);
    }

    fn set_state(&self, agent: &str, state: AgentState, error: Option<&str>) {
        let _ = self.store.set_state(agent, state, error);
        self.observe(Observation::State { agent: agent.to_owned(), state });
    }

    /// Starts a turn task for the agent unless it has one.
    fn wake(self: &Arc<Self>, agent: &str) {
        if self.closing.is_cancelled() {
            return;
        }
        let mut running = self.running.lock().unwrap();
        if running.contains_key(agent) || self.removing.lock().unwrap().contains(agent) {
            return;
        }
        let cancel = self.closing.child_token();
        let harness = self.clone();
        let id = agent.to_owned();
        let task = self.runtime.spawn({
            let cancel = cancel.clone();
            async move { harness.run(&id, cancel).await }
        });
        running.insert(agent.to_owned(), Run { cancel, task: Some(task) });
    }

    /// Runs turns until one ends with no mail pending, then settles the agent's state.
    async fn run(self: Arc<Self>, agent: &str, cancel: CancellationToken) {
        let Ok(_slot) = self.turns.clone().acquire_owned().await else { return };
        loop {
            let ended = self.turn(agent, &cancel).await;
            if self.closing.is_cancelled() {
                return;
            }
            let mut running = self.running.lock().unwrap();
            match ended {
                // Mail that arrived after the last check is picked up here, under the lock
                // `wake` takes, so none is stranded.
                Ok(Ended::Idle) if self.store.pending(agent).is_ok_and(|p| !p.is_empty()) => continue,
                Ok(Ended::Idle | Ended::Interrupted) => self.set_state(agent, AgentState::Idle, None),
                Ok(Ended::Closing) => return,
                Err(error) => self.set_state(agent, AgentState::Failed, Some(&format!("{error:#}"))),
            }
            running.remove(agent);
            return;
        }
    }

    /// One model call, with its progress forwarded to observers: streamed text and tool
    /// arguments when `stream`, and holds, which always end with `Held { hold: None }`. `None`
    /// when the turn is cancelled.
    async fn call_model(
        &self,
        agent: &str,
        provider: &dyn Provider,
        request: Request<'_>,
        stream: bool,
        cancel: &CancellationToken,
    ) -> Result<Option<Completion>> {
        let held = AtomicBool::new(false);
        let progress = |progress: Progress| match progress {
            Progress::Event(event) => self.observe(Observation::Provider { agent: agent.to_owned(), event }),
            Progress::Text(text) if stream => {
                self.observe(Observation::TextDelta { agent: agent.to_owned(), text: text.to_owned() })
            }
            Progress::ToolArguments { call_id, name, delta } if stream => {
                self.observe(Observation::ToolArgumentsDelta {
                    agent: agent.to_owned(),
                    call_id: call_id.to_owned(),
                    name: name.to_owned(),
                    delta: delta.to_owned(),
                })
            }
            Progress::Text(_) | Progress::ToolArguments { .. } => {}
            Progress::Held(hold) => {
                held.store(hold.is_some(), Ordering::Relaxed);
                self.observe(Observation::Held { agent: agent.to_owned(), hold });
            }
        };
        let completion = tokio::select! {
            completion = provider.complete(request, &progress) => completion.map(Some),
            _ = cancel.cancelled() => Ok(None),
        };
        if held.load(Ordering::Relaxed) {
            self.observe(Observation::Held { agent: agent.to_owned(), hold: None });
        }
        completion
    }

    /// Delivers mail and runs model calls and tools until nothing awaits an answer. When the
    /// context is nearly full, the next call summarizes the conversation instead. It offers the
    /// same tools as every call, so the conversation so far is read from the prompt cache.
    async fn turn(&self, agent: &str, cancel: &CancellationToken) -> Result<Ended> {
        let record = self.agent(agent)?;
        let spec = &record.spec;
        let setup = self.setup(agent, spec)?;
        let mut transcript = self.store.transcript(agent)?;
        self.close_dangling_calls(agent, &mut transcript)?;
        let machine: Arc<dyn Machine> = match &spec.machine {
            #[cfg(target_os = "linux")]
            MachineSpec::Sandbox(sandbox) => {
                self.sandboxes.as_ref().context("sandboxes are not enabled")?.sandbox(agent, sandbox.clone())?
            }
            #[cfg(target_os = "linux")]
            MachineSpec::Direct(direct) => Arc::new(match &self.host {
                Some(host) => Direct::outside(direct.clone(), host.clone()),
                None => Direct::new(direct.clone()),
            }),
            #[cfg(not(target_os = "linux"))]
            MachineSpec::Direct(direct) => Arc::new(Direct::new(direct.clone())),
        };
        let context = |call_id: &str| ToolContext {
            agent: agent.to_owned(),
            call_id: call_id.to_owned(),
            machine: machine.clone(),
            mailbox: self.mailbox.clone(),
            cancel: cancel.clone(),
        };
        let mut announced = record.state == AgentState::Running;
        let mut context_tokens = record.context_tokens;
        loop {
            if cancel.is_cancelled() {
                return Ok(if self.closing.is_cancelled() { Ended::Closing } else { Ended::Interrupted });
            }
            self.deliver(agent, &mut transcript)?;
            if !matches!(
                transcript.items().last(),
                Some(Item::Input { .. } | Item::ToolResult { .. } | Item::Compaction { .. })
            ) {
                return Ok(Ended::Idle);
            }
            if !announced {
                self.set_state(agent, AgentState::Running, None);
                announced = true;
            }
            let compacting = spec.context_window.is_some_and(|window| context_tokens * 10 > window * 8);
            let mut items: Vec<Item> = visible(&transcript.entries).iter().map(|e| e.item.clone()).collect();
            if compacting {
                items.push(Item::Input { from: "user".into(), text: COMPACT.into(), images: Vec::new() });
            }
            let request = setup.request(agent, spec, &items);
            let Some(completion) = self.call_model(agent, &*setup.provider, request, !compacting, cancel).await? else {
                continue;
            };
            drop(items);
            // After a compaction attempt the next call proceeds and measures the context anew.
            context_tokens = if compacting { 0 } else { completion.usage.input };
            self.store.add_usage(agent, completion.usage, Some(context_tokens))?;
            self.observe(Observation::Usage { agent: agent.to_owned(), usage: completion.usage });
            if compacting {
                let summary: Vec<&str> = (completion.items.iter())
                    .filter_map(|item| if let Item::Assistant { text } = item { Some(text.as_str()) } else { None })
                    .collect();
                // No summary, such as when the model called a tool instead: the context stays whole.
                if !summary.is_empty() {
                    self.append(agent, &mut transcript, Item::Compaction { summary: summary.join("\n") }, None)?;
                }
                continue;
            }
            let calls: Vec<(String, String, String)> = (completion.items.iter())
                .filter_map(|item| match item {
                    Item::ToolCall { call_id, name, arguments } => {
                        Some((call_id.clone(), name.clone(), arguments.clone()))
                    }
                    _ => None,
                })
                .collect();
            for item in completion.items {
                self.append(agent, &mut transcript, item, None)?;
            }
            // Mail is read at the next tool boundary: once it arrives, the batch's remaining calls
            // are not run, and the model sees the mail before deciding what to do next.
            let mut mail_arrived = false;
            for (call_id, name, arguments) in calls {
                let output = if cancel.is_cancelled() {
                    ToolOutput::error(SKIPPED_CALL)
                } else if mail_arrived {
                    ToolOutput::error(SKIPPED_FOR_MAIL)
                } else {
                    let output = call_tool(&setup.tools, &context(&call_id), &name, &arguments).await;
                    mail_arrived = self.store.pending(agent).is_ok_and(|p| !p.is_empty());
                    output
                };
                let delivers = output.delivers;
                let seq = self.append(agent, &mut transcript, Item::ToolResult { call_id, output }, delivers)?;
                if let Some(mail) = delivers {
                    self.store.delivered(&[(mail, seq)])?;
                }
            }
        }
    }

    /// Appends an item and shows it to observers. Returns its sequence number.
    fn append(&self, agent: &str, transcript: &mut Transcript, item: Item, event: Option<i64>) -> Result<u64> {
        let entry = transcript.append(item, event)?;
        let seq = entry.seq;
        self.observe(Observation::Item { agent: agent.to_owned(), entry });
        Ok(seq)
    }

    /// Appends queued mail as input. Mail already in the transcript (a crash between the
    /// append and the database update) is only marked delivered.
    fn deliver(&self, agent: &str, transcript: &mut Transcript) -> Result<()> {
        let pending = self.store.pending(agent)?;
        if pending.is_empty() {
            return Ok(());
        }
        let present: HashMap<i64, u64> = transcript.entries.iter().filter_map(|e| Some((e.event?, e.seq))).collect();
        let mut delivered = Vec::with_capacity(pending.len());
        for mail in pending {
            let seq = match present.get(&mail.id) {
                Some(&seq) => seq,
                None => {
                    let input = Item::Input { from: mail.from, text: mail.text, images: mail.images };
                    self.append(agent, transcript, input, Some(mail.id))?
                }
            };
            delivered.push((mail.id, seq));
        }
        self.store.delivered(&delivered)
    }

    /// A harness that stopped mid-tool leaves calls without results; the model needs one
    /// for every call.
    fn close_dangling_calls(&self, agent: &str, transcript: &mut Transcript) -> Result<()> {
        for call_id in dangling_calls(&transcript.entries) {
            self.append(agent, transcript, no_result(call_id, INTERRUPTED_CALL), None)?;
        }
        Ok(())
    }

    /// What every model call of an agent is made with.
    fn setup(&self, agent: &str, spec: &AgentSpec) -> Result<Setup> {
        let provider = self.providers.get(&spec.provider);
        let provider = provider.with_context(|| format!("unknown provider {}", spec.provider))?.clone();
        let tools: Vec<Arc<dyn Tool>> = spec.tools.iter().filter_map(|name| self.tools.get(name).cloned()).collect();
        let tool_specs = (tools.iter())
            .map(|t| ToolSpec { name: t.name().to_owned(), description: t.description(), parameters: t.parameters() })
            .collect();
        let system = system_prompt(&spec.system_prompt, agent, &tools);
        Ok(Setup { provider, tools, tool_specs, system })
    }
}

struct Setup {
    provider: Arc<dyn Provider>,
    tools: Vec<Arc<dyn Tool>>,
    tool_specs: Vec<ToolSpec>,
    system: String,
}

impl Setup {
    fn request<'a>(&'a self, agent: &'a str, spec: &'a AgentSpec, items: &'a [Item]) -> Request<'a> {
        Request {
            model: &spec.model,
            reasoning_effort: spec.reasoning_effort.as_deref(),
            cache_key: agent,
            system: &self.system,
            tools: &self.tool_specs,
            hosted: &[],
            items,
        }
    }
}

/// The calls that have no result.
fn dangling_calls(entries: &[Entry]) -> Vec<String> {
    let answered: HashSet<&str> = (entries.iter().map(|entry| &entry.item))
        .filter_map(|i| if let Item::ToolResult { call_id, .. } = i { Some(call_id.as_str()) } else { None })
        .collect();
    (entries.iter().map(|entry| &entry.item))
        .filter_map(|i| match i {
            Item::ToolCall { call_id, .. } if !answered.contains(call_id.as_str()) => Some(call_id.clone()),
            _ => None,
        })
        .collect()
}

fn no_result(call_id: String, why: &str) -> Item {
    Item::ToolResult { call_id, output: ToolOutput::error(why) }
}

async fn call_tool(tools: &[Arc<dyn Tool>], context: &ToolContext, name: &str, arguments: &str) -> ToolOutput {
    let Some(tool) = tools.iter().find(|t| t.name() == name) else {
        return ToolOutput::error(format!("Tool {name} not found"));
    };
    match crate::tools::parse_arguments(arguments) {
        Ok(args) => tool.call(context, args).await,
        Err(error) => ToolOutput::error(
            serde_json::json!({
                "error": format!("Invalid JSON arguments for {name}: {error}. Send a corrected tool call."),
                "INVALID_JSON": arguments,
            })
            .to_string(),
        ),
    }
}

/// The agent's own prompt and id, then the tool list and usage rules as Pi arranges them.
fn system_prompt(base: &str, agent: &str, tools: &[Arc<dyn Tool>]) -> String {
    let mut prompt = format!("{}\n\nYour agent id is {agent}.", base.trim_end());
    let listed: Vec<String> =
        tools.iter().filter(|t| !t.snippet().is_empty()).map(|t| format!("- {}: {}", t.name(), t.snippet())).collect();
    if !listed.is_empty() {
        prompt.push_str("\n\nAvailable tools:\n");
        prompt.push_str(&listed.join("\n"));
    }
    let guidelines: Vec<String> = tools.iter().flat_map(|t| t.guidelines()).map(|g| format!("- {g}")).collect();
    if !guidelines.is_empty() {
        prompt.push_str("\n\nGuidelines:\n");
        prompt.push_str(&guidelines.join("\n"));
    }
    prompt
}
