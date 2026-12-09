//! Bounded LRU store for OpenAI Responses API objects (`/v1/responses/{id}`,
//! `/input_items`, `/cancel`, `DELETE`, `previous_response_id`).

use std::collections::{HashMap, VecDeque};

use serde_json::Value;

#[derive(Debug, Clone)]
pub struct StoredResponse {
    pub id: String,
    pub payload: Value,
    pub input_items: Vec<Value>,
    pub prompt_tokens: Vec<i32>,
    pub output_tokens: Vec<i32>,
    pub approx_bytes: usize,
}

#[derive(Debug)]
pub struct ResponsesStore {
    max_records: usize,
    max_bytes: usize,
    total_bytes: usize,
    order: VecDeque<String>,
    records: HashMap<String, StoredResponse>,
}

impl ResponsesStore {
    pub fn new(max_records: usize, max_bytes: usize) -> Self {
        Self {
            max_records: max_records.max(1),
            max_bytes: max_bytes.max(1024),
            total_bytes: 0,
            order: VecDeque::new(),
            records: HashMap::new(),
        }
    }

    pub fn insert(&mut self, rec: StoredResponse) {
        if let Some(old) = self.records.remove(&rec.id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
            self.order.retain(|id| id != &rec.id);
        }
        self.total_bytes += rec.approx_bytes;
        self.order.push_back(rec.id.clone());
        self.records.insert(rec.id.clone(), rec);
        self.evict();
    }

    pub fn get(&self, id: &str) -> Option<&StoredResponse> {
        self.records.get(id)
    }

    pub fn delete(&mut self, id: &str) -> bool {
        if let Some(old) = self.records.remove(id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
            self.order.retain(|x| x != id);
            true
        } else {
            false
        }
    }

    pub fn mark_cancelled(&mut self, id: &str) -> Option<Value> {
        let rec = self.records.get_mut(id)?;
        if let Some(obj) = rec.payload.as_object_mut() {
            obj.insert("status".into(), Value::String("cancelled".into()));
        }
        Some(rec.payload.clone())
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    fn evict(&mut self) {
        while (self.records.len() > self.max_records || self.total_bytes > self.max_bytes)
            && self.records.len() > 1
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.records.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
            }
        }
    }
}
