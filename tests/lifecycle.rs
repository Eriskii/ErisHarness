//! An agent's settings, credentials, context size, compaction, retries and removal.

mod common;

use common::model::{Model, Reply, calls, completed, says};
use common::{block_on, direct, harness, items, settle};
use erisharness::agent::{AgentSpec, AgentState, Item, Observation, Usage};
use erisharness::provider::{Authorization, Credentials, Progress, ProviderEvent};
use erisharness::{Harness, tools};
use futures_util::future::BoxFuture;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

fn spec(cwd: &Path) -> AgentSpec {
    AgentSpec {
        model: "model-one".into(),
        reasoning_effort: Some("high".into()),
        metadata: json!({"name": "worker", "type": "default"}),
        ..direct(cwd)
    }
}

#[test]
fn each_agent_chooses_its_model_and_effort_and_can_change_them() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![says("one"), says("two")]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "first").unwrap();
    settle(&h, &agent, AgentState::Idle);
    h.update_agent(&agent, |spec| {
        spec.model = "model-two".into();
        spec.reasoning_effort = None;
    })
    .unwrap();
    h.send(&agent, "user", "second").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let requests = model.requests();
    assert_eq!(requests[0]["model"], "model-one");
    assert_eq!(requests[0]["reasoning"], json!({"effort": "high", "summary": "auto"}));
    assert_eq!(requests[1]["model"], "model-two");
    assert!(requests[1].get("reasoning").is_none(), "{}", requests[1]);
    assert_eq!(h.agent(&agent).unwrap().spec.model, "model-two");
    let error = h.update_agent(&agent, |spec| spec.provider = "missing".into()).unwrap_err();
    assert!(error.to_string().contains("unknown provider missing"), "{error}");
    assert_eq!(h.agent(&agent).unwrap().spec.provider, "test");
}

struct Account;

impl Credentials for Account {
    fn authorize(&self) -> BoxFuture<'_, anyhow::Result<Authorization>> {
        Box::pin(async {
            Ok(Authorization {
                token: "account-token".into(),
                headers: vec![("chatgpt-account-id".into(), "acct-1".into())],
            })
        })
    }
}

#[test]
fn credentials_supply_headers_and_requests_carry_a_cache_key() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![says("hi")]);
    let h = block_on(
        Harness::builder(temp.path().join("state"))
            .provider("test", model.provider_with(Arc::new(Account)))
            .tools(tools::builtin())
            .open(),
    )
    .unwrap();
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "hello").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let script = model.script.lock().unwrap();
    assert_eq!(script.auth, ["Bearer account-token"]);
    assert_eq!(script.headers[0]["chatgpt-account-id"], "acct-1");
    assert_eq!(script.headers[0]["x-test"], "1");
    assert_eq!(script.requests[0]["prompt_cache_key"], json!(agent));
}

#[test]
fn the_record_tracks_the_latest_context_size() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![calls("c1", "bash", json!({"command": "true"})), says("done")]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    assert_eq!(h.agent(&agent).unwrap().context_tokens, 0);
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let record = h.agent(&agent).unwrap();
    assert_eq!(record.context_tokens, 10);
    assert_eq!(record.usage.input, 20);
}

#[test]
fn a_full_context_is_compacted_into_a_summary_and_the_turn_continues() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![
        calls("c1", "bash", json!({"command": "echo lots of output"})),
        says("The user asked for output; bash printed it."),
        says("Finished after compaction."),
    ]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(AgentSpec { context_window: Some(12), ..spec(temp.path()) }).unwrap();
    h.send(&agent, "user", "print things").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let requests = model.requests();
    assert_eq!(requests.len(), 3);
    let compaction = &requests[1];
    // The same tools, so the summary reads the context from the prompt cache.
    assert_eq!(compaction["tools"], requests[0]["tools"]);
    let instruction = compaction["input"].as_array().unwrap().last().unwrap()["content"][0]["text"].clone();
    assert!(instruction.as_str().unwrap().contains("summary"), "{instruction}");
    assert_eq!(
        requests[2]["input"],
        json!([{"role": "user", "content": [{"type": "input_text", "text":
            "The conversation so far was compacted. Summary:\n\nThe user asked for output; bash printed it.\n\nContinue from here."}]}])
    );
    let items = items(&h, &agent);
    assert!(
        matches!(&items[..], [
            Item::Input { .. },
            Item::ToolCall { .. },
            Item::ToolResult { .. },
            Item::Compaction { summary },
            Item::Assistant { text },
        ] if summary == "The user asked for output; bash printed it." && text == "Finished after compaction."),
        "{items:#?}"
    );
}

#[test]
fn a_compaction_without_a_summary_leaves_the_context_whole() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![
        calls("c1", "bash", json!({"command": "true"})),
        calls("c2", "bash", json!({"command": "echo instead of a summary"})),
        says("carried on"),
    ]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(AgentSpec { context_window: Some(12), ..spec(temp.path()) }).unwrap();
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    assert_eq!(model.requests().len(), 3);
    let items = items(&h, &agent);
    assert!(
        matches!(&items[..], [
            Item::Input { .. },
            Item::ToolCall { .. },
            Item::ToolResult { .. },
            Item::Assistant { text },
        ] if text == "carried on"),
        "{items:#?}"
    );
}

#[test]
fn a_host_can_draft_a_summary_aside_and_put_it_in_place() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![
        calls("c1", "bash", json!({"command": "true"})),
        says("Done."),
        says("A draft."),
        calls("d1", "bash", json!({"command": "touch made"})),
        says("Carried on."),
    ]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let before = items(&h, &agent);

    // What the agent would be sent next, and then what is asked aside.
    let ask = |text: &str| Item::Input { from: "user".into(), text: text.into(), images: Vec::new() };
    let mut said = vec![ask(erisharness::COMPACT)];
    let streamed = std::sync::Mutex::new(String::new());
    let progress = |progress: Progress| {
        if let Progress::Text(text) = progress {
            streamed.lock().unwrap().push_str(text);
        }
    };
    let draft = block_on(h.aside(&agent, &said, &progress)).unwrap();
    assert!(matches!(&draft.items[..], [Item::Assistant { text }] if text == "A draft."), "{:?}", draft.items);
    assert_eq!(*streamed.lock().unwrap(), "A draft.");
    said.extend(draft.items);
    said.push(ask("shorter"));
    let called = block_on(h.aside(&agent, &said, &|_| {})).unwrap();
    assert!(matches!(&called.items[..], [Item::ToolCall { .. }]), "{:?}", called.items);
    let requests = model.requests();
    let [main, first, second] = &requests[1..] else { panic!("{} requests", requests.len()) };
    for key in ["tools", "instructions", "model", "prompt_cache_key"] {
        assert_eq!(first[key], main[key], "{key}");
    }
    let input = |request: &serde_json::Value| request["input"].as_array().unwrap().clone();
    assert!(input(first).starts_with(&input(main)));
    assert!(input(second).starts_with(&input(first)));

    // The agent kept nothing of it, and its call was not run.
    assert_eq!(format!("{:?}", items(&h, &agent)), format!("{before:?}"));
    assert!(!temp.path().join("made").exists());
    let record = h.agent(&agent).unwrap();
    assert_eq!((record.state, record.usage.input, record.context_tokens), (AgentState::Idle, 40, 10));

    h.compact(&agent, "Edited by hand.").unwrap();
    assert_eq!(h.agent(&agent).unwrap().context_tokens, 0);
    assert_eq!(model.requests().len(), 4, "putting it in place asks the model nothing");
    h.send(&agent, "user", "go on").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let last = input(model.requests().last().unwrap());
    assert_eq!(last.len(), 2, "{last:#?}");
    assert!(last[0]["content"][0]["text"].as_str().unwrap().contains("Summary:\n\nEdited by hand."), "{last:#?}");
    assert_eq!(last[1]["content"][0]["text"], "go on");
}

#[test]
fn an_aside_leaves_a_busy_agent_alone_and_can_be_added_once_it_is_idle() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![
        calls("c1", "bash", json!({"command": "while [ ! -e go ]; do sleep 0.05; done"})),
        says("On the side."),
        says("Done."),
        says("Yes."),
    ]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    assert!(!h.is_busy(&agent));
    h.send(&agent, "user", "wait").unwrap();
    assert!(h.is_busy(&agent));
    let called = || items(&h, &agent).iter().any(|item| matches!(item, Item::ToolCall { .. }));
    while !called() {
        std::thread::sleep(Duration::from_millis(10));
    }
    let ask = Item::Input { from: "user".into(), text: "what are you doing?".into(), images: Vec::new() };
    let answer = block_on(h.aside(&agent, std::slice::from_ref(&ask), &|_| {})).unwrap();
    let asked = model.requests().pop().unwrap()["input"].as_array().unwrap().clone();
    assert_eq!(asked.len(), 4, "{asked:#?}");
    assert_eq!(asked[2]["output"], "This tool call is still running.");
    assert_eq!(items(&h, &agent).len(), 2, "the aside left something in the conversation");
    let aside: Vec<Item> = [vec![ask], answer.items].concat();
    for refused in [h.extend(&agent, aside.clone()), h.compact(&agent, "too soon")] {
        assert!(refused.unwrap_err().to_string().contains("busy"));
    }

    std::fs::write(temp.path().join("go"), "").unwrap();
    settle(&h, &agent, AgentState::Idle);
    // What the agent itself was last given is how full its context is.
    assert_eq!(h.agent(&agent).unwrap().context_tokens, 10);
    let mut observations = h.subscribe();
    h.extend(&agent, aside.clone()).unwrap();
    let kept = items(&h, &agent);
    assert_eq!(kept[4..], aside);
    assert!(matches!(observations.try_recv(), Ok(Observation::Item { entry, .. }) if entry.seq == 4));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(model.requests().len(), 3, "adding it started a turn");
    h.send(&agent, "user", "sure?").unwrap();
    settle(&h, &agent, AgentState::Idle);
    assert_eq!(model.requests().last().unwrap()["input"].as_array().unwrap().len(), 7);
}

#[test]
fn each_model_call_reports_its_usage() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![calls("c1", "bash", json!({"command": "true"})), says("done")]);
    let h = harness(&temp.path().join("state"), &model);
    let mut observations = h.subscribe();
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let mut calls = Vec::new();
    while let Ok(observation) = observations.try_recv() {
        if let Observation::Usage { usage, .. } = observation {
            calls.push(usage);
        }
    }
    let each = Usage { input: 10, cached_input: 4, cache_write: 0, output: 5, reasoning: 1 };
    assert_eq!(calls, [each, each]);
    assert_eq!(
        h.agent(&agent).unwrap().usage,
        Usage { input: 20, cached_input: 8, cache_write: 0, output: 10, reasoning: 2 }
    );
}

#[test]
fn tool_arguments_stream_to_observers_before_the_call_runs() {
    let temp = tempfile::tempdir().unwrap();
    let call = |index: u64, id: &str, arguments: &str| {
        let item = json!({"type": "function_call", "id": format!("fc_{id}"), "call_id": id, "name": "bash", "arguments": arguments});
        json!({"type": "response.output_item.done", "output_index": index, "item": item})
    };
    let added = |index: u64, id: &str| {
        let item =
            json!({"type": "function_call", "id": format!("fc_{id}"), "call_id": id, "name": "bash", "arguments": ""});
        json!({"type": "response.output_item.added", "output_index": index, "item": item})
    };
    let delta = |index: u64, text: &str| json!({"type": "response.function_call_arguments.delta", "output_index": index, "delta": text});
    let model = Model::start(vec![
        Reply::Events(vec![
            added(1, "c1"),
            delta(1, "{\"command\":"),
            delta(1, "\"true\"}"),
            call(1, "c1", "{\"command\":\"true\"}"),
            added(2, "c2"),
            delta(2, "{\"command\":\"true\"}"),
            call(2, "c2", "{\"command\":\"true\"}"),
            completed(),
        ]),
        says("done"),
    ]);
    let h = harness(&temp.path().join("state"), &model);
    let mut observations = h.subscribe();
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let mut seen = Vec::new();
    while let Ok(observation) = observations.try_recv() {
        match observation {
            Observation::ToolArgumentsDelta { call_id, name, delta, .. } => {
                seen.push(format!("{call_id} {name} {delta}"))
            }
            Observation::Item { entry, .. } => match entry.item {
                Item::ToolCall { call_id, .. } => seen.push(format!("call {call_id}")),
                Item::ToolResult { call_id, .. } => seen.push(format!("result {call_id}")),
                _ => {}
            },
            _ => {}
        }
    }
    assert_eq!(
        seen,
        [
            "c1 bash {\"command\":",
            "c1 bash \"true\"}",
            "c2 bash {\"command\":\"true\"}",
            "call c1",
            "call c2",
            "result c1",
            "result c2"
        ]
    );
}

#[test]
fn a_database_without_cache_write_totals_gains_them() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("state");
    std::fs::create_dir_all(dir.join("transcripts/old")).unwrap();
    let db = rusqlite::Connection::open(dir.join("harness.db")).unwrap();
    db.execute_batch(
        "CREATE TABLE agents (id TEXT PRIMARY KEY, spec TEXT NOT NULL, state TEXT NOT NULL, error TEXT,
            held INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0, context_tokens INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL);",
    )
    .unwrap();
    let spec = serde_json::to_string(&spec(temp.path())).unwrap();
    db.execute(
        "INSERT INTO agents (id, spec, state, input_tokens, cached_tokens, created_at) VALUES ('old', ?1, 'idle', 7, 3, 0)",
        [spec],
    )
    .unwrap();
    drop(db);
    let h = harness(&dir, &Model::start(vec![]));
    assert_eq!(h.agent("old").unwrap().usage, Usage { input: 7, cached_input: 3, ..Usage::default() });
}

#[test]
fn retries_are_reported_to_observers() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![Reply::Status(503, vec![("retry-after-ms", "1")]), says("ok")]);
    let h = harness(&temp.path().join("state"), &model);
    let mut observations = h.subscribe();
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "go").unwrap();
    settle(&h, &agent, AgentState::Idle);
    let mut retries = Vec::new();
    while let Ok(observation) = observations.try_recv() {
        if let Observation::Provider { event: event @ ProviderEvent::Retry { .. }, .. } = observation {
            retries.push(event);
        }
    }
    assert!(
        matches!(&retries[..], [ProviderEvent::Retry { attempt: 1, status: Some(503), delay_ms: 1, .. }]),
        "{retries:?}"
    );
}

#[test]
fn removing_an_agent_stops_it_and_deletes_its_state() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![calls("c1", "bash", json!({"command": "sleep 30"}))]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    h.send(&agent, "user", "sleep").unwrap();
    settle(&h, &agent, AgentState::Running);
    let transcript = h.transcript_path(&agent);
    assert!(transcript.exists());
    block_on(async { tokio::time::timeout(Duration::from_secs(10), h.remove_agent(&agent)).await }).unwrap().unwrap();
    assert!(!transcript.parent().unwrap().exists());
    assert!(h.agent(&agent).is_err());
    assert!(h.send(&agent, "user", "hello").is_err());
    let others = h.create_agent(spec(temp.path())).unwrap();
    assert!(h.agent(&others).is_ok());
}

#[test]
fn reading_a_transcript_changes_nothing_on_disk() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![]);
    let h = harness(&temp.path().join("state"), &model);
    let agent = h.create_agent(spec(temp.path())).unwrap();
    assert!(h.transcript(&agent).unwrap().is_empty());
    assert!(!h.transcript_path(&agent).exists(), "a read creates no transcript");
    assert!(h.transcript("no-such-agent").is_err());
}

/// Hosts read transcripts and mail agents at any moment, also while one is being removed. The
/// removal still succeeds, leaves nothing on disk, and no turn starts for the removed agent.
#[test]
fn removing_agents_while_others_read_and_mail_them_always_completes() {
    let temp = tempfile::tempdir().unwrap();
    let model = Model::start(vec![]);
    let h = harness(&temp.path().join("state"), &model);
    for round in 0..40 {
        model.push(calls(&format!("c{round}"), "bash", json!({"command": "sleep 30"})));
        let agent = h.create_agent(spec(temp.path())).unwrap();
        h.send(&agent, "user", "sleep").unwrap();
        settle(&h, &agent, AgentState::Running);
        // Its own turn has asked by now, so any request after this is from another.
        let asked = round + 1;
        while model.requests().len() < asked {
            std::thread::sleep(Duration::from_millis(1));
        }
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy: Vec<_> = (0..2)
            .map(|n| {
                let (h, agent, done) = (h.clone(), agent.clone(), done.clone());
                std::thread::spawn(move || {
                    while !done.load(std::sync::atomic::Ordering::Relaxed) {
                        let _ = if n == 0 {
                            h.transcript(&agent).map(drop)
                        } else {
                            h.send(&agent, "peer", "hi").map(drop)
                        };
                    }
                })
            })
            .collect();
        let removed = block_on(async { tokio::time::timeout(Duration::from_secs(10), h.remove_agent(&agent)).await });
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        busy.into_iter().for_each(|t| t.join().unwrap());
        removed.unwrap().unwrap_or_else(|e| panic!("round {round}: {e:#}"));
        assert!(!h.transcript_path(&agent).parent().unwrap().exists(), "round {round}");
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(model.requests().len(), asked, "round {round}: a removed agent started a turn");
    }
}

#[test]
fn agents_are_listed_with_the_metadata_their_host_gave_them() {
    let temp = tempfile::tempdir().unwrap();
    let h = harness(&temp.path().join("state"), &Model::start(vec![]));
    let first = h.create_agent(spec(temp.path())).unwrap();
    let second = h
        .create_agent(AgentSpec { metadata: json!({"name": "reviewer", "parent": first}), ..spec(temp.path()) })
        .unwrap();
    let agents = h.agents().unwrap();
    assert_eq!(agents.iter().map(|a| a.id.clone()).collect::<Vec<_>>(), [first.clone(), second.clone()]);
    assert_eq!(agents[1].spec.metadata, json!({"name": "reviewer", "parent": first}));
    h.update_agent(&second, |spec| spec.metadata["name"] = json!("renamed")).unwrap();
    assert_eq!(h.agent(&second).unwrap().spec.metadata["name"], "renamed");
}
