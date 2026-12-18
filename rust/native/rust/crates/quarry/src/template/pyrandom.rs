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

//! `CPython`'s `random.Random(seed)` for an int seed, enough for `_make_boundary`:
//! `MT19937` seeded by `init_by_array` over the 32-bit words of `abs(seed)`, and `choice` by
//! `_randbelow_with_getrandbits`.

/// A word of a 624-word state index, which always fits.
fn word(index: usize) -> u32 {
    u32::try_from(index).unwrap_or(u32::MAX)
}

/// The Mersenne Twister state.
struct Mt {
    state: [u32; 624],
    index: usize,
}

impl Mt {
    fn init_genrand(s: u32) -> Mt {
        let mut state = [0u32; 624];
        state[0] = s;
        for i in 1..624 {
            state[i] = 1_812_433_253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(word(i));
        }
        Mt { state, index: 624 }
    }

    /// `random.seed(seed)` for an int: the 32-bit words of `abs(seed)`, least significant
    /// first (`key`, one 0 word for 0).
    fn from_words(mut key: Vec<u32>) -> Mt {
        if key.is_empty() {
            key.push(0);
        }
        let mut mt = Mt::init_genrand(19_650_218);
        let s = &mut mt.state;
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..624.max(key.len()) {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[j])
                .wrapping_add(word(j));
            i += 1;
            j += 1;
            if i >= 624 {
                s[0] = s[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(word(i));
            i += 1;
            if i >= 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        s[0] = 0x8000_0000;
        mt
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.state[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.state[k] = v;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `_randbelow_with_getrandbits(n)` for 0 < n < 2**32.
    fn below(&mut self, n: u32) -> u32 {
        let k = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - k);
            if r < n {
                return r;
            }
        }
    }
}

/// The 32-bit words of `abs(n)` for an integer written in decimal (an optional sign, then
/// digits), least significant first; None for other text.
fn words_of_decimal(digits: &str) -> Option<Vec<u32>> {
    let digits = digits.strip_prefix(['-', '+']).unwrap_or(digits);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut words: Vec<u32> = Vec::new();
    for digit in digits.bytes() {
        let mut carry = u64::from(digit - b'0');
        for word in &mut words {
            let next = u64::from(*word) * 10 + carry;
            *word = u32::try_from(next & 0xFFFF_FFFF).unwrap_or(0);
            carry = next >> 32;
        }
        if carry > 0 {
            words.push(u32::try_from(carry).unwrap_or(0));
        }
    }
    Some(words)
}

/// `_make_boundary(seed)`: five choices from A-Z0-9.
#[must_use]
pub fn boundary(seed: i128) -> String {
    let mut n = seed.unsigned_abs();
    let mut key = Vec::new();
    while n > 0 {
        key.push(u32::try_from(n & 0xFFFF_FFFF).unwrap_or(0));
        n >>= 32;
    }
    boundary_of_words(key)
}

/// `_make_boundary(seed)` for an integer seed of any size, written in decimal digits, as a
/// configuration holds it; None for text that is not an integer.
#[must_use]
pub fn boundary_of_decimal(seed: &str) -> Option<String> {
    words_of_decimal(seed).map(boundary_of_words)
}

fn boundary_of_words(key: Vec<u32>) -> String {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut mt = Mt::from_words(key);
    (0..5)
        .map(|_| char::from(alphabet[usize::try_from(mt.below(36)).unwrap_or(0)]))
        .collect()
}
