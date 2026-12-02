use crate::config::Settings;
use std::collections::{HashMap, HashSet};
mod parser;

/// A cache of values.
#[derive(Debug)]
pub struct Cache {
    items: HashMap<String, String>,
}

pub trait Store: Send {
    fn get(&self, key: &str) -> Option<String>;
}

impl Store for Cache {
    fn get(&self, key: &str) -> Option<String> {
        self.items.get(key).cloned()
    }
}

impl Cache {
    pub fn new() -> Self {
        Cache { items: HashMap::new() }
    }
}

pub mod util {
    pub fn hash(input: &str) -> u64 {
        compute(input.as_bytes())
    }
}

pub enum Mode {
    Fast,
    Slow,
}
