//! Model providers. A [`Provider`] turns an agent's transcript into the model's next items;
//! the harness knows nothing about wire formats. Transport, credentials and model policy all
//! stay inside the provider.
//!
//! Three are built in: [`Responses`] for the OpenAI Responses API, [`ChatCompletions`] for
//! OpenAI-compatible Chat Completions, and [`Anthropic`] for the Anthropic Messages API, by API
//! key or Claude subscription. Each takes an endpoint and credentials, so any service speaking
//! one of these formats, such as OpenCode Go, needs no provider of its own.

pub mod anthropic;
mod chat;
mod gate;
pub mod responses;
mod transport;

pub use anthropic::{Anthropic, AnthropicAuth, AnthropicConfig, CacheRetention, ClaudeCode, Thinking};
pub use chat::{ChatCompletions, ChatCompletionsConfig};
pub use gate::{Permit, RateGate};
pub use responses::{Responses, ResponsesConfig};

use crate::agent::{Image, Item, Usage};
use futures_util::future::BoxFuture;
use serde_json::Value;

pub trait Provider: Send + Sync {
    /// Runs one model call, reporting its [`Progress`]. Dropping the future cancels the call.
    fn complete<'a>(
        &'a self,
        request: Request<'a>,
        progress: &'a (dyn Fn(Progress) + Send + Sync),
    ) -> BoxFuture<'a, anyhow::Result<Completion>>;
}

pub struct Request<'a> {
    pub model: &'a str,
    pub reasoning_effort: Option<&'a str>,
    /// Stable per conversation, so the provider can reuse its prompt cache.
    pub cache_key: &'a str,
    pub system: &'a str,
    pub tools: &'a [ToolSpec],
    /// Tools the provider runs on its own servers within the call, such as web search. Their
    /// results reach the model inside the same call and are not kept in the transcript.
    pub hosted: &'a [Hosted],
    pub items: &'a [Item],
}

/// A tool the provider runs itself. A provider that has no such tool fails the call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hosted {
    /// The provider's web search: OpenAI's `web_search`, Anthropic's `web_search_20250305`,
    /// searching at most `max_uses` times in the call where the provider counts them.
    WebSearch { max_uses: u32 },
}

pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug)]
pub struct Completion {
    pub items: Vec<Item>,
    pub usage: Usage,
    /// Pages the provider's hosted tools consulted or the answer cites, in the order given.
    pub sources: Vec<Source>,
}

/// A page a hosted tool found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub url: String,
    pub title: String,
}

impl Source {
    /// Adds a source unless its URL is in `sources` already.
    pub(crate) fn add(sources: &mut Vec<Source>, url: &str, title: &str) {
        if !url.is_empty() && !sources.iter().any(|s| s.url == url) {
            sources.push(Source { url: url.into(), title: title.into() });
        }
    }
}

/// What a model call reports while it runs.
pub enum Progress<'a> {
    /// Assistant text as it streams.
    Text(&'a str),
    /// A tool call's arguments as they stream: the next piece of their JSON. The whole call
    /// comes in the [`Completion`], and only that one is run.
    ToolArguments {
        call_id: &'a str,
        name: &'a str,
        delta: &'a str,
    },
    /// The call is waiting, or with `None`, goes on after waiting.
    Held(Option<Hold>),
    Event(ProviderEvent),
}

/// Why a model call is waiting instead of running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// Every slot of the account's [`RateGate`] is taken; the call waits its turn.
    Queued,
    /// The provider rate-limited the account; calls wait until this time (Unix milliseconds).
    RateLimited { until: u64 },
}

/// Transport diagnostics, the same for every provider.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProviderEvent {
    /// Only rate-limit, retry and request-id headers; never authentication or cookies.
    Response {
        status: u16,
        headers: Vec<(String, String)>,
    },
    Retry {
        attempt: u32,
        status: Option<u16>,
        message: String,
        delay_ms: u64,
    },
}

/// Authorizes each request, so logins, storage and refresh stay with the host.
pub trait Credentials: Send + Sync {
    fn authorize(&self) -> BoxFuture<'_, anyhow::Result<Authorization>>;
}

pub struct Authorization {
    pub token: String,
    /// Sent along with the token, such as an account id.
    pub headers: Vec<(String, String)>,
}

/// A token that never changes, such as an API key.
pub struct StaticToken(pub String);

impl Credentials for StaticToken {
    fn authorize(&self) -> BoxFuture<'_, anyhow::Result<Authorization>> {
        Box::pin(async move { Ok(Authorization { token: self.0.clone(), headers: Vec::new() }) })
    }
}

/// What the model reads for an item in the user's role: the user's mail as written, another
/// agent's mail under a line naming it, and a compaction's summary with how to take it.
pub fn user_text(item: &Item) -> Option<String> {
    match item {
        Item::Input { from, text, .. } if from == "user" => Some(text.clone()),
        Item::Input { from, text, .. } => Some(format!("[Message from agent {from}]\n{text}")),
        Item::Compaction { summary } => {
            Some(format!("The conversation so far was compacted. Summary:\n\n{summary}\n\nContinue from here."))
        }
        _ => None,
    }
}

/// The images sent with an item in the user's role, which follow its text.
pub fn user_images(item: &Item) -> &[Image] {
    match item {
        Item::Input { images, .. } => images,
        _ => &[],
    }
}
