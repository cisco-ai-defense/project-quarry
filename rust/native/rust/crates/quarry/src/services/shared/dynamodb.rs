// Copyright 2026 Cisco Systems, Inc. and its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

//! `DynamoDB` item mapping and scheduling for the shared result cache.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::{Future, poll_fn};
use std::pin::pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aws_sdk_dynamodb::Client;
use aws_sdk_dynamodb::primitives::Blob;
use aws_sdk_dynamodb::types::{AttributeValue, KeysAndAttributes, PutRequest, WriteRequest};
use tokio::sync::{Notify, Semaphore, mpsc, oneshot, watch};

use crate::config::DynamoDbTier;
use crate::providers::bedrock::DynamoHttp;
use crate::services::call::{CallKey, KEY_PREFIX};
use crate::services::shared::Frame;
use crate::services::shared::ReadResult;
use crate::services::shared::SharedTier;
use crate::services::shared::TierError;
use crate::services::shared::TierFuture;

const READ_BATCH: usize = 100;
const WRITE_BATCH: usize = 25;
const WRITE_SLOTS: usize = 4;
const QUEUED_BYTES: usize = 64 << 20;
const ITEM_BYTES: usize = 400 << 10;
const ENTRY_OVERHEAD: usize = 128 + size_of::<CallKey>();
const NUMBER_BYTES: usize = 21;
const CONNECT_PROBE: CallKey = {
    let mut key = [0; 37];
    key.first_chunk_mut::<5>()
        .unwrap()
        .copy_from_slice(KEY_PREFIX);
    CallKey(key)
};

type Item = HashMap<String, AttributeValue>;
type Reader = (CallKey, oneshot::Sender<ReadResult>);

pub(crate) struct DynamoDb {
    state: Arc<State>,
    readers: mpsc::Sender<Reader>,
}

struct State {
    settings: DynamoDbTier,
    runtime: tokio::runtime::Handle,
    client: Mutex<Connection>,
    read_slots: Semaphore,
    writes: Mutex<Writes>,
    drained: Notify,
    queued: Notify,
}

struct Connection {
    client: Option<Client>,
    connecting: Option<watch::Receiver<Option<Result<Client, TierError>>>>,
    retry_at: Instant,
    backoff: Duration,
}

#[derive(Default)]
struct Writes {
    order: VecDeque<CallKey>,
    frames: HashMap<CallKey, Vec<u8>>,
    bytes: usize,
    active: bool,
    in_flight: HashSet<CallKey>,
}

impl DynamoDb {
    pub(crate) fn new(settings: DynamoDbTier, runtime: tokio::runtime::Handle) -> DynamoDb {
        let state = Arc::new(State {
            settings,
            runtime,
            client: Mutex::new(Connection {
                client: None,
                connecting: None,
                retry_at: Instant::now(),
                backoff: Duration::from_secs(1),
            }),
            read_slots: Semaphore::new(8),
            writes: Mutex::new(Writes::default()),
            drained: Notify::new(),
            queued: Notify::new(),
        });
        let (readers, receiver) = mpsc::channel(READ_BATCH * 64);
        state
            .runtime
            .spawn(Arc::clone(&state).serve_reads(receiver));
        DynamoDb { state, readers }
    }
}

impl SharedTier for DynamoDb {
    fn get(&self, key: CallKey) -> TierFuture<'_, ReadResult> {
        Box::pin(async move {
            let read = async {
                let (send, receive) = oneshot::channel();
                self.readers
                    .send((key, send))
                    .await
                    .map_err(|_| TierError::Closed)?;
                receive.await.map_err(|_| TierError::Closed)?
            };
            tokio::time::timeout(duration(self.state.settings.read_timeout_seconds), read)
                .await
                .map_err(|_| TierError::Timeout)?
        })
    }

    fn start(&self) -> TierFuture<'_, Result<(), TierError>> {
        Box::pin(async move { self.state.connect().await.map(|_| ()) })
    }

    fn get_many(&self, keys: Vec<CallKey>) -> TierFuture<'_, Vec<ReadResult>> {
        Box::pin(async move {
            let now = tokio::time::Instant::now();
            let deadline = now.checked_add(duration(self.state.settings.read_timeout_seconds));
            let mut found = Vec::with_capacity(keys.len());
            for group in keys.chunks(READ_BATCH) {
                let read = self.state.read_frames(group);
                match deadline {
                    Some(deadline) => {
                        if let Ok(frames) = tokio::time::timeout_at(deadline, read).await {
                            found.extend(frames);
                        } else {
                            found.resize_with(keys.len(), || Err(TierError::Timeout));
                            break;
                        }
                    }
                    None => found.extend(read.await),
                }
            }
            found
        })
    }

    fn put(&self, key: CallKey, frame: Vec<u8>) -> Result<(), TierError> {
        if frame.len() > self.state.max_frame_bytes() {
            return Err(TierError::Capacity);
        }
        let mut writes = self
            .state
            .writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let bytes = writes.bytes + frame.len();
        let bytes = match writes.frames.get(&key) {
            Some(previous) => bytes - previous.len(),
            None => bytes + ENTRY_OVERHEAD,
        };
        if bytes > QUEUED_BYTES {
            return Err(TierError::Capacity);
        }
        writes.bytes = bytes;
        if writes.frames.insert(key, frame).is_none() {
            writes.order.push_back(key);
        }
        if writes.active {
            self.state.queued.notify_one();
        } else {
            writes.active = true;
            self.state
                .runtime
                .spawn(Arc::clone(&self.state).serve_writes());
        }
        Ok(())
    }

    fn flush(&self) -> TierFuture<'_, Result<(), TierError>> {
        Box::pin(async move {
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    let drained = self.state.drained.notified();
                    if !self
                        .state
                        .writes
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .active
                    {
                        break;
                    }
                    drained.await;
                }
            })
            .await
            .map_err(|_| TierError::Timeout)
        })
    }
}

impl State {
    fn max_frame_bytes(&self) -> usize {
        let c = &self.settings.columns;
        let names = c.key.len() + c.value.len() + c.expires.len();
        let sort = c
            .sort_key
            .as_ref()
            .map_or(0, |name| name.len() + NUMBER_BYTES);
        let key = if c.key_type == "B" { 37 } else { 69 };
        ITEM_BYTES.saturating_sub(names + key + NUMBER_BYTES + sort)
    }

    fn item_key(&self, key: CallKey) -> Item {
        let c = &self.settings.columns;
        let value = if c.key_type == "B" {
            AttributeValue::B(Blob::new(key.0.to_vec()))
        } else {
            AttributeValue::S(key.text())
        };
        let mut item = HashMap::from([(c.key.clone(), value)]);
        if let Some(sort) = &c.sort_key {
            item.insert(sort.clone(), AttributeValue::N("0".to_owned()));
        }
        item
    }

    fn item_frame(&self, item: &Item) -> ReadResult {
        let columns = &self.settings.columns;
        let expires = item
            .get(&columns.expires)
            .map(|value| {
                value
                    .as_n()
                    .map_err(|_| TierError::InvalidFrame)?
                    .parse::<u64>()
                    .map_err(|_| TierError::InvalidFrame)
            })
            .transpose()?;
        let frame = item
            .get(&columns.value)
            .and_then(|value| value.as_b().ok())
            .ok_or(TierError::InvalidFrame)?;
        if frame.as_ref().len() > self.max_frame_bytes() {
            return Err(TierError::Capacity);
        }
        Ok(Some(Frame {
            bytes: frame.as_ref().to_vec(),
            expires,
        }))
    }

    async fn connect(self: &Arc<Self>) -> Result<Client, TierError> {
        let mut receiver = {
            let mut connection = self.client.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(client) = &connection.client {
                return Ok(client.clone());
            }
            if let Some(receiver) = connection
                .connecting
                .as_ref()
                .filter(|receiver| receiver.has_changed().is_ok())
            {
                receiver.clone()
            } else {
                if Instant::now() < connection.retry_at {
                    return Err(TierError::Transport);
                }
                let (sender, receiver) = watch::channel(None);
                connection.connecting = Some(receiver.clone());
                let state = Arc::clone(self);
                self.runtime.spawn(async move {
                    state.open_client(sender).await;
                });
                receiver
            }
        };
        receiver
            .wait_for(Option::is_some)
            .await
            .map_err(|_| TierError::Closed)?
            .as_ref()
            .expect("wait_for guarantees Some")
            .clone()
    }

    async fn open_client(
        self: Arc<Self>,
        sender: watch::Sender<Option<Result<Client, TierError>>>,
    ) {
        let opened = tokio::time::timeout(duration(self.settings.connect_timeout_seconds), async {
            let mut loader = aws_config::defaults(aws_config::BehaviorVersion::latest())
                .http_client(DynamoHttp(duration(self.settings.connect_timeout_seconds)))
                .retry_config(aws_config::retry::RetryConfig::disabled());
            if let Some(profile) = &self.settings.aws_profile {
                loader = loader.profile_name(profile);
            }
            if let Some(region) = &self.settings.region {
                loader = loader.region(aws_config::Region::new(region.clone()));
            }
            let mut config = aws_sdk_dynamodb::config::Builder::from(&loader.load().await);
            if let Some(endpoint) = &self.settings.endpoint {
                config = config.endpoint_url(endpoint);
            }
            let client = Client::from_conf(config.build());
            self.get_items(&client, vec![self.item_key(CONNECT_PROBE)])
                .await?;
            Ok(client)
        })
        .await
        .map_err(|_| TierError::Timeout)
        .and_then(std::convert::identity);
        {
            let mut connection = self.client.lock().unwrap_or_else(PoisonError::into_inner);
            if let Ok(client) = &opened {
                connection.client = Some(client.clone());
                connection.backoff = Duration::from_secs(1);
            } else {
                connection.retry_at = Instant::now() + connection.backoff;
                connection.backoff = (connection.backoff * 2).min(Duration::from_secs(60));
            }
            connection.connecting = None;
        }
        let _ = sender.send(Some(opened));
    }

    async fn get_items(
        &self,
        client: &Client,
        mut keys: Vec<Item>,
    ) -> Result<Vec<Item>, TierError> {
        let mut items = Vec::with_capacity(keys.len());
        let mut stalls = 0u32;
        while !keys.is_empty() {
            let requested = keys.len();
            let request = KeysAndAttributes::builder()
                .set_keys(Some(keys))
                .build()
                .map_err(|_| TierError::InvalidFrame)?;
            let response = client
                .batch_get_item()
                .request_items(&self.settings.table, request)
                .send()
                .await
                .map_err(|_| TierError::Transport)?;
            if let Some(found) = response
                .responses
                .and_then(|mut tables| tables.remove(&self.settings.table))
            {
                items.extend(found);
            }
            keys = response
                .unprocessed_keys
                .and_then(|mut tables| tables.remove(&self.settings.table))
                .map_or_default(|remaining| remaining.keys);
            if keys.is_empty() {
                break;
            }
            if keys.len() < requested {
                stalls = 0;
            } else {
                stalls += 1;
                if stalls >= 5 {
                    return Err(TierError::Transport);
                }
                tokio::time::sleep(Duration::from_millis(50 << (stalls - 1))).await;
            }
        }
        Ok(items)
    }

    async fn serve_reads(self: Arc<Self>, mut receiver: mpsc::Receiver<Reader>) {
        let slots = Arc::new(tokio::sync::Semaphore::new(8));
        let mut readers = Vec::with_capacity(READ_BATCH);
        while receiver.recv_many(&mut readers, READ_BATCH).await != 0 {
            let Ok(slot) = Arc::clone(&slots).acquire_owned().await else {
                break;
            };
            let state = Arc::clone(&self);
            let batch = std::mem::replace(&mut readers, Vec::with_capacity(READ_BATCH));
            self.runtime.spawn(async move {
                state.read_batch(batch).await;
                drop(slot);
            });
        }
    }

    async fn read_batch(self: &Arc<Self>, mut batch: Vec<Reader>) {
        batch.retain(|(_, sender)| !sender.is_closed());
        if batch.is_empty() {
            return;
        }
        let keys: Vec<_> = batch.iter().map(|(key, _)| *key).collect();
        for ((_, reader), frame) in batch.into_iter().zip(self.read_frames(&keys).await) {
            let _ = reader.send(frame);
        }
    }

    async fn read_frames(self: &Arc<Self>, keys: &[CallKey]) -> Vec<ReadResult> {
        let result = tokio::time::timeout(duration(self.settings.read_timeout_seconds), async {
            let _slot = self
                .read_slots
                .acquire()
                .await
                .map_err(|_| TierError::Closed)?;
            let client = self.connect().await?;
            let unique: std::collections::HashSet<_> = keys.iter().copied().collect();
            let request = unique.into_iter().map(|key| self.item_key(key)).collect();
            self.get_items(&client, request).await
        })
        .await
        .map_err(|_| TierError::Timeout)
        .and_then(std::convert::identity);
        match result {
            Ok(items) => {
                let columns = &self.settings.columns;
                let mut by_key = HashMap::with_capacity(items.len());
                for item in &items {
                    if let Some(key) = self.key_bytes(item)
                        && columns.sort_key.as_ref().is_none_or(|name| {
                            item.get(name)
                                .and_then(|value| value.as_n().ok())
                                .is_some_and(|value| value == "0")
                        })
                    {
                        by_key.insert(key, item);
                    } else {
                        super::report("read", &TierError::InvalidFrame);
                    }
                }
                keys.iter()
                    .map(|key| {
                        by_key
                            .get(&key.0)
                            .map_or(Ok(None), |item| self.item_frame(item))
                    })
                    .collect()
            }
            Err(error) => keys.iter().map(|_| Err(error.clone())).collect(),
        }
    }

    fn key_bytes(&self, item: &Item) -> Option<[u8; 37]> {
        let value = item.get(&self.settings.columns.key)?;
        if self.settings.columns.key_type == "B" {
            return value.as_b().ok()?.as_ref().try_into().ok();
        }
        let hex = value
            .as_s()
            .ok()?
            .strip_prefix(std::str::from_utf8(KEY_PREFIX).ok()?)?;
        if hex.len() != 64 {
            return None;
        }
        let mut key = CONNECT_PROBE.0;
        for (index, word) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
            key[index + 5] = u8::from_str_radix(std::str::from_utf8(word).ok()?, 16).ok()?;
        }
        Some(key)
    }

    async fn serve_writes(self: Arc<Self>) {
        let mut in_flight = tokio::task::JoinSet::new();
        loop {
            while in_flight.len() < WRITE_SLOTS {
                let batch = self.take_writes();
                if batch.is_empty() {
                    break;
                }
                let state = Arc::clone(&self);
                in_flight.spawn(async move {
                    let keys: Vec<_> = batch.iter().map(|(key, _)| *key).collect();
                    if let Err(error) = state.write_batch(batch).await {
                        super::report("write", &error);
                    }
                    keys
                });
            }
            let finished = if in_flight.is_empty() {
                None
            } else {
                let can_queue = in_flight.len() < WRITE_SLOTS;
                let mut next = pin!(in_flight.join_next());
                let mut queued = pin!(self.queued.notified());
                match poll_fn(|cx| {
                    if let Poll::Ready(result) = next.as_mut().poll(cx) {
                        Poll::Ready(Some(result))
                    } else if can_queue && queued.as_mut().poll(cx).is_ready() {
                        Poll::Ready(None)
                    } else {
                        Poll::Pending
                    }
                })
                .await
                {
                    Some(result) => result,
                    None => continue,
                }
            };
            if let Some(finished) = finished {
                let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
                if let Ok(keys) = finished {
                    writes.in_flight.retain(|key| !keys.contains(key));
                } else {
                    super::report("write", &TierError::Closed);
                    // A failed task's keys have no published outcome. Drain tasks already
                    // running before allowing their keys to be queued again.
                    if in_flight.is_empty() {
                        writes.in_flight.clear();
                    }
                }
            } else {
                let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
                if writes.order.is_empty() {
                    writes.active = false;
                    self.drained.notify_waiters();
                    break;
                }
                writes.in_flight.clear();
            }
        }
    }

    fn take_writes(&self) -> Vec<(CallKey, Vec<u8>)> {
        let mut writes = self.writes.lock().unwrap_or_else(PoisonError::into_inner);
        let mut batch = Vec::with_capacity(WRITE_BATCH);
        let available = writes.order.len();
        for _ in 0..available {
            let key = writes.order.pop_front().expect("queue length is fixed");
            if !writes.in_flight.insert(key) {
                writes.order.push_back(key);
                continue;
            }
            let frame = writes
                .frames
                .remove(&key)
                .expect("the queue holds this frame");
            writes.bytes -= ENTRY_OVERHEAD + frame.len();
            batch.push((key, frame));
            if batch.len() == WRITE_BATCH {
                break;
            }
        }
        batch
    }

    async fn write_batch(
        self: &Arc<Self>,
        batch: Vec<(CallKey, Vec<u8>)>,
    ) -> Result<(), TierError> {
        let client = self.connect().await?;
        let mut writes = batch
            .into_iter()
            .map(|(key, frame)| {
                let mut item = self.item_key(key);
                item.insert(
                    self.settings.columns.value.clone(),
                    AttributeValue::B(Blob::new(frame)),
                );
                let put = PutRequest::builder()
                    .set_item(Some(item))
                    .build()
                    .map_err(|_| TierError::InvalidFrame)?;
                Ok(WriteRequest::builder().put_request(put).build())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut failure = TierError::Transport;
        for attempt in 0..5 {
            if attempt != 0 {
                tokio::time::sleep(Duration::from_millis(50 << (attempt - 1))).await;
            }
            let expires =
                AttributeValue::N((epoch() + self.settings.ttl_seconds).ceil().to_string());
            for request in &mut writes {
                let put = request
                    .put_request
                    .as_mut()
                    .ok_or(TierError::InvalidFrame)?;
                put.item
                    .insert(self.settings.columns.expires.clone(), expires.clone());
            }
            let request = client
                .batch_write_item()
                .request_items(&self.settings.table, writes.clone());
            match tokio::time::timeout(
                duration(self.settings.write_timeout_seconds),
                request.send(),
            )
            .await
            {
                Ok(Ok(response)) => {
                    writes = response
                        .unprocessed_items
                        .and_then(|mut tables| tables.remove(&self.settings.table))
                        .unwrap_or_default();
                    if writes.is_empty() {
                        return Ok(());
                    }
                    failure = TierError::Transport;
                }
                Ok(Err(_)) => failure = TierError::Transport,
                Err(_) => failure = TierError::Timeout,
            }
        }
        Err(failure)
    }
}

fn duration(seconds: f64) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX)
}

fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |time| time.as_secs_f64())
}
