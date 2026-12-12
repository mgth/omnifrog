//! TLS for the downloads: which key exchange groups and cipher suites the
//! client offers, and in which order.
//!
//! The default follows the project's crypto rules: TLS 1.3 only, the hybrid
//! `X25519MLKEM768` first (traffic recorded today cannot be decrypted later
//! by a quantum computer), then P-384, X25519 and P-256 for a server that
//! only speaks classical key exchange (github.com and codeload.github.com, in
//! December 2026), and only the suites with a 256-bit key.
//!
//! Both lists come from the configuration (`tls:` in the file), so an
//! algorithm can be dropped or swapped without a rebuild. Only TLS 1.3
//! suites can be named, and rustls offers a protocol version only when its
//! provider holds a suite for it: TLS 1.2 is never offered. No group is pure
//! ML-KEM: every post-quantum group keeps a classical leg.
//!
//! The provider is aws-lc-rs, the one rustls provider with ML-KEM.

use crate::{Error, Result};
use rustls::SupportedCipherSuite;
use rustls::crypto::aws_lc_rs::{self, cipher_suite, kx_group};
use rustls::crypto::{CryptoProvider, SupportedKxGroup};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;

/// A key exchange group, by the name the configuration file gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Group {
    /// Hybrid: X25519 and ML-KEM-768.
    #[serde(rename = "X25519MLKEM768")]
    X25519Mlkem768,
    /// Hybrid: P-256 and ML-KEM-768.
    #[serde(rename = "SecP256r1MLKEM768")]
    P256Mlkem768,
    /// Hybrid: P-384 and ML-KEM-1024.
    #[serde(rename = "SecP384r1MLKEM1024")]
    P384Mlkem1024,
    #[serde(rename = "P-384")]
    P384,
    #[serde(rename = "X25519")]
    X25519,
    #[serde(rename = "P-256")]
    P256,
}

impl Group {
    fn rustls(self) -> &'static dyn SupportedKxGroup {
        match self {
            Self::X25519Mlkem768 => kx_group::X25519MLKEM768,
            Self::P256Mlkem768 => kx_group::SECP256R1MLKEM768,
            Self::P384Mlkem1024 => kx_group::SECP384R1MLKEM1024,
            Self::P384 => kx_group::SECP384R1,
            Self::X25519 => kx_group::X25519,
            Self::P256 => kx_group::SECP256R1,
        }
    }
}

/// A TLS 1.3 cipher suite, by its IANA name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Suite {
    #[serde(rename = "TLS_AES_256_GCM_SHA384")]
    Aes256Gcm,
    #[serde(rename = "TLS_CHACHA20_POLY1305_SHA256")]
    Chacha20Poly1305,
    #[serde(rename = "TLS_AES_128_GCM_SHA256")]
    Aes128Gcm,
}

impl Suite {
    fn rustls(self) -> SupportedCipherSuite {
        match self {
            Self::Aes256Gcm => cipher_suite::TLS13_AES_256_GCM_SHA384,
            Self::Chacha20Poly1305 => cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
            Self::Aes128Gcm => cipher_suite::TLS13_AES_128_GCM_SHA256,
        }
    }
}

/// What the downloads offer, most preferred first in both lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tls {
    pub groups: Vec<Group>,
    pub suites: Vec<Suite>,
}

impl Default for Tls {
    fn default() -> Self {
        Self {
            groups: vec![
                Group::X25519Mlkem768,
                Group::P384,
                Group::X25519,
                Group::P256,
            ],
            suites: vec![Suite::Aes256Gcm, Suite::Chacha20Poly1305],
        }
    }
}

impl Tls {
    /// Whether this is the built-in choice, which the configuration file
    /// then leaves out so a later default reaches it.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The rustls provider offering exactly these groups and suites.
    pub fn provider(&self) -> Result<CryptoProvider> {
        check("tls.groups", &self.groups)?;
        check("tls.suites", &self.suites)?;
        Ok(CryptoProvider {
            cipher_suites: self.suites.iter().map(|s| s.rustls()).collect(),
            kx_groups: self.groups.iter().map(|g| g.rustls()).collect(),
            ..aws_lc_rs::default_provider()
        })
    }

    /// An HTTP agent whose TLS is this, with `timeout` for the whole of one
    /// request. No proxy, as before: the environment's is not read.
    pub fn agent(&self, timeout: Duration) -> Result<ureq::Agent> {
        let tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::Rustls)
            .root_certs(ureq::tls::RootCerts::WebPki)
            .unversioned_rustls_crypto_provider(Arc::new(self.provider()?))
            .build();
        let config = ureq::Agent::config_builder()
            .tls_config(tls)
            .proxy(None)
            .timeout_global(Some(timeout))
            .build();
        Ok(ureq::Agent::new_with_config(config))
    }
}

/// An empty list offers nothing a server could pick; a repeated entry is
/// an illegal ClientHello some servers refuse.
fn check<T: PartialEq + std::fmt::Debug>(key: &str, list: &[T]) -> Result<()> {
    if list.is_empty() {
        return Err(Error::Message(format!("`{key}` is empty")));
    }
    for (i, item) in list.iter().enumerate() {
        if list[..i].contains(item) {
            return Err(Error::Message(format!("`{key}` names {item:?} twice")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;

    // IANA code points.
    const X25519MLKEM768: u16 = 0x11ec;
    const SECP384R1: u16 = 0x0018;
    const X25519: u16 = 0x001d;
    const SECP256R1: u16 = 0x0017;
    const AES_256_GCM: u16 = 0x1302;
    const CHACHA20: u16 = 0x1303;
    const TLS13: u16 = 0x0304;

    /// What a ClientHello offers.
    #[derive(Debug, Default)]
    struct Hello {
        suites: Vec<u16>,
        versions: Vec<u16>,
        groups: Vec<u16>,
        key_shares: Vec<u16>,
    }

    struct Cursor<'a>(&'a [u8]);

    impl<'a> Cursor<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            let (head, rest) = self.0.split_at(n);
            self.0 = rest;
            head
        }
        fn u8(&mut self) -> usize {
            self.take(1)[0] as usize
        }
        fn u16(&mut self) -> usize {
            let b = self.take(2);
            (b[0] as usize) << 8 | b[1] as usize
        }
        fn u24(&mut self) -> usize {
            let b = self.take(3);
            (b[0] as usize) << 16 | (b[1] as usize) << 8 | b[2] as usize
        }
        fn u16s(bytes: &[u8]) -> Vec<u16> {
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect()
        }
    }

    fn parse(record: &[u8]) -> Hello {
        let mut r = Cursor(record);
        assert_eq!(r.u8(), 0x16, "a handshake record");
        r.take(2);
        let len = r.u16();
        let mut h = Cursor(r.take(len));
        assert_eq!(h.u8(), 1, "a ClientHello");
        let len = h.u24();
        let mut c = Cursor(h.take(len));
        c.take(2 + 32);
        let n = c.u8();
        c.take(n);
        let n = c.u16();
        let mut hello = Hello {
            suites: Cursor::u16s(c.take(n)),
            ..Hello::default()
        };
        let n = c.u8();
        c.take(n);
        let n = c.u16();
        let mut ext = Cursor(c.take(n));
        while !ext.0.is_empty() {
            let kind = ext.u16();
            let n = ext.u16();
            let mut body = Cursor(ext.take(n));
            match kind {
                0x002b => {
                    let n = body.u8();
                    hello.versions = Cursor::u16s(body.take(n));
                }
                0x000a => {
                    let n = body.u16();
                    hello.groups = Cursor::u16s(body.take(n));
                }
                0x0033 => {
                    let n = body.u16();
                    let mut shares = Cursor(body.take(n));
                    while !shares.0.is_empty() {
                        hello.key_shares.push(shares.u16() as u16);
                        let n = shares.u16();
                        shares.take(n);
                    }
                }
                _ => {}
            }
        }
        hello
    }

    /// The ClientHello the download agent sends, caught by a listener that
    /// never answers.
    fn hello(tls: &Tls) -> Hello {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let agent = tls.agent(Duration::from_secs(5)).unwrap();
        let client = std::thread::spawn(move || {
            let _ = agent.get(format!("https://localhost:{port}/")).call();
        });
        let (mut socket, _) = listener.accept().unwrap();
        let mut head = [0u8; 5];
        socket.read_exact(&mut head).unwrap();
        let len = u16::from_be_bytes([head[3], head[4]]) as usize;
        let mut record = head.to_vec();
        record.resize(5 + len, 0);
        socket.read_exact(&mut record[5..]).unwrap();
        drop(socket);
        client.join().unwrap();
        parse(&record)
    }

    #[test]
    fn the_default_offers_tls_1_3_only_the_hybrid_group_first_and_256_bit_suites() {
        let hello = hello(&Tls::default());
        assert_eq!(hello.versions, [TLS13]);
        assert_eq!(hello.groups, [X25519MLKEM768, SECP384R1, X25519, SECP256R1]);
        assert_eq!(hello.key_shares.first(), Some(&X25519MLKEM768));
        assert_eq!(hello.suites, [AES_256_GCM, CHACHA20]);
    }

    #[test]
    fn the_configuration_sets_the_groups_and_suites_offered() {
        let tls: Tls = serde_yaml_ng::from_str(
            "groups: [P-384, X25519]\nsuites: [TLS_CHACHA20_POLY1305_SHA256]\n",
        )
        .unwrap();
        let hello = hello(&tls);
        assert_eq!(hello.versions, [TLS13]);
        assert_eq!(hello.groups, [SECP384R1, X25519]);
        assert_eq!(hello.suites, [CHACHA20]);
    }

    #[test]
    fn an_empty_or_repeated_list_is_refused() {
        let empty = Tls {
            groups: Vec::new(),
            ..Tls::default()
        };
        assert!(empty.provider().is_err());
        let twice = Tls {
            suites: vec![Suite::Aes256Gcm, Suite::Aes256Gcm],
            ..Tls::default()
        };
        assert!(twice.provider().is_err());
    }

    #[test]
    fn an_unknown_name_and_a_tls_1_2_suite_do_not_parse() {
        assert!(serde_yaml_ng::from_str::<Tls>("groups: [MLKEM768]\n").is_err());
        assert!(
            serde_yaml_ng::from_str::<Tls>("suites: [TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384]\n")
                .is_err()
        );
    }

    /// Every host the catalogue downloads from, and the archive `setup`
    /// fetches, still answers the default: the first KiB of one file each,
    /// redirects (to the CDNs) followed. Needs the network: run it with
    /// `cargo test -p omnifrog-core tls -- --ignored`.
    #[test]
    #[ignore = "network"]
    fn every_download_host_answers_the_default() {
        let catalogue = include_str!("../../../models.yaml");
        let mut urls: Vec<String> = vec![format!(
            "https://github.com/ZFTurbo/Music-Source-Separation-Training/archive/{}.zip",
            crate::setup::MSST_COMMIT
        )];
        let mut hosts: Vec<&str> = Vec::new();
        for start in catalogue.match_indices("https://").map(|(i, _)| i) {
            let url = &catalogue[start..];
            let url = &url[..url
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '}' | ','))
                .unwrap_or(url.len())];
            let host = url["https://".len()..].split('/').next().unwrap();
            if !hosts.contains(&host) {
                hosts.push(host);
                urls.push(url.to_string());
            }
        }
        let agent = Tls::default().agent(Duration::from_secs(60)).unwrap();
        let mut failed = Vec::new();
        for url in &urls {
            let mut first = [0u8; 1024];
            let got = agent
                .get(url)
                .call()
                .map_err(|e| e.to_string())
                .and_then(|r| {
                    r.into_body()
                        .into_reader()
                        .read(&mut first)
                        .map_err(|e| e.to_string())
                });
            match got {
                Ok(n) if n > 0 => {}
                Ok(_) => failed.push(format!("{url}: empty")),
                Err(e) => failed.push(format!("{url}: {e}")),
            }
        }
        assert!(failed.is_empty(), "{failed:#?}");
    }
}
