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
use ureq::config::{AutoHeaderValue, ConfigBuilder};
use ureq::tls::RootCerts;
use ureq::typestate::AgentScope;

/// How long a download waits to connect, apart from how long it may take.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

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
///
/// Checked as the configuration is read: a misspelled key, an empty list
/// or a repeated entry is an error there, before `setup` or a run changes
/// anything, rather than a silent return to the default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawTls")]
pub struct Tls {
    pub groups: Vec<Group>,
    pub suites: Vec<Suite>,
}

/// The `tls:` key as written, before [`Tls`] checks it.
#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawTls {
    groups: Vec<Group>,
    suites: Vec<Suite>,
}

impl Default for RawTls {
    fn default() -> Self {
        let Tls { groups, suites } = Tls::default();
        Self { groups, suites }
    }
}

impl TryFrom<RawTls> for Tls {
    type Error = Error;

    fn try_from(raw: RawTls) -> Result<Self> {
        let tls = Self {
            groups: raw.groups,
            suites: raw.suites,
        };
        tls.check()?;
        Ok(tls)
    }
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

    fn check(&self) -> Result<()> {
        check("tls.groups", &self.groups)?;
        check("tls.suites", &self.suites)
    }

    /// The rustls provider offering exactly these groups and suites.
    pub fn provider(&self) -> Result<CryptoProvider> {
        self.check()?;
        Ok(CryptoProvider {
            cipher_suites: self.suites.iter().map(|s| s.rustls()).collect(),
            kx_groups: self.groups.iter().map(|g| g.rustls()).collect(),
            ..aws_lc_rs::default_provider()
        })
    }

    /// An HTTP agent whose TLS is this, with `timeout` for the whole of one
    /// request and 30 seconds, as ureq 2 had, to connect. HTTPS only, redirects included: a plain `http://` URL, or a
    /// redirect to one, is refused before anything is sent. No proxy, as
    /// before: the environment's is not read.
    pub fn agent(&self, timeout: Duration) -> Result<ureq::Agent> {
        let config = self.agent_config(timeout, RootCerts::WebPki)?.build();
        Ok(ureq::Agent::new_with_config(config))
    }

    /// [`Self::agent`]'s settings, trusting `roots`; the tests trust their
    /// own certificate and serve plain HTTP on loopback through it.
    pub(crate) fn agent_config(
        &self,
        timeout: Duration,
        roots: RootCerts,
    ) -> Result<ConfigBuilder<AgentScope>> {
        let tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::Rustls)
            .root_certs(roots)
            .unversioned_rustls_crypto_provider(Arc::new(self.provider()?))
            .build();
        Ok(ureq::Agent::config_builder()
            .tls_config(tls)
            .https_only(true)
            // `download` follows them, resolving each as ureq 2 did.
            .max_redirects(0)
            // Files land as sent: nothing is decoded (see `download`).
            .accept_encoding(AutoHeaderValue::Provided(Arc::new("identity".to_string())))
            .proxy(None)
            .timeout_global(Some(timeout))
            // A firewall that drops the packets would otherwise hold the
            // download in TCP retries for as long as `timeout` allows.
            .timeout_connect(Some(CONNECT_TIMEOUT)))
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
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_be_bytes(*c))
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

    /// The configuration file with this `tls:` key.
    fn config(tls: &str) -> std::result::Result<crate::config::Config, serde_yaml_ng::Error> {
        serde_yaml_ng::from_str(&format!("tls: {tls}\n"))
    }

    #[test]
    fn a_bad_tls_key_fails_the_configuration_as_it_is_read() {
        for bad in [
            // Misspelled: not a silent return to the default.
            "{group: [X25519MLKEM768]}",
            "{suite: [TLS_AES_256_GCM_SHA384]}",
            "{groups: []}",
            "{suites: [TLS_AES_256_GCM_SHA384, TLS_AES_256_GCM_SHA384]}",
            // Post-quantum alone, and a TLS 1.2 suite, cannot be named.
            "{groups: [MLKEM768]}",
            "{suites: [TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384]}",
        ] {
            assert!(config(bad).is_err(), "{bad} was accepted");
        }
        let one = config("{groups: [X25519MLKEM768]}").unwrap();
        assert_eq!(one.tls.groups, [Group::X25519Mlkem768]);
        assert_eq!(one.tls.suites, Tls::default().suites);
    }

    #[test]
    fn the_default_stays_out_of_the_saved_configuration() {
        let saved = serde_yaml_ng::to_string(&crate::config::Config::default()).unwrap();
        assert!(!saved.contains("tls"), "{saved}");
        let mut custom = crate::config::Config::default();
        custom.tls.groups = vec![Group::P384];
        let saved = serde_yaml_ng::to_string(&custom).unwrap();
        let back: crate::config::Config = serde_yaml_ng::from_str(&saved).unwrap();
        assert_eq!(back.tls, custom.tls);
    }

    #[test]
    fn an_empty_or_repeated_list_built_in_code_is_refused() {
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

    /// A loopback listener, and whether anything connected to it.
    fn untouched(listener: &TcpListener) -> bool {
        listener.set_nonblocking(true).unwrap();
        matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock)
    }

    #[test]
    fn a_plain_http_url_is_refused_before_connecting() {
        let plain = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = plain.local_addr().unwrap().port();
        let agent = Tls::default().agent(Duration::from_secs(5)).unwrap();
        let err = agent
            .get(format!("http://127.0.0.1:{port}/model.ckpt"))
            .call()
            .unwrap_err();
        assert!(matches!(err, ureq::Error::RequireHttpsOnly(_)), "{err}");
        assert!(untouched(&plain));
    }

    /// An HTTPS server on loopback, under a P-384 certificate for
    /// `localhost` the client is told to trust, that answers one request
    /// with `response` and reports what its handshake settled on.
    fn https_once(response: String) -> (u16, RootCerts, std::thread::JoinHandle<(String, String)>) {
        use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
        use std::io::Write;
        let key = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P384_SHA384).unwrap();
        let cert = rcgen::CertificateParams::new(vec!["localhost".to_string()])
            .unwrap()
            .self_signed(&key)
            .unwrap();
        let roots =
            RootCerts::new_with_certs(&[ureq::tls::Certificate::from_der(cert.der()).to_owned()]);
        let server = rustls::ServerConfig::builder_with_provider(Arc::new(
            Tls::default().provider().unwrap(),
        ))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key.serialize_der())),
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (socket, _) = listener.accept().unwrap();
            let conn = rustls::ServerConnection::new(Arc::new(server)).unwrap();
            let mut tls = rustls::StreamOwned::new(conn, socket);
            let mut request = Vec::new();
            let mut byte = [0u8; 1];
            while !request.ends_with(b"\r\n\r\n") {
                tls.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
            }
            tls.write_all(response.as_bytes()).unwrap();
            tls.flush().unwrap();
            let group = format!(
                "{:?}",
                tls.conn.negotiated_key_exchange_group().unwrap().name()
            );
            let suite = format!("{:?}", tls.conn.negotiated_cipher_suite().unwrap().suite());
            tls.conn.send_close_notify();
            let _ = tls.flush();
            (group, suite)
        });
        (port, roots, handle)
    }

    #[test]
    fn a_redirect_from_https_to_plain_http_is_refused() {
        let plain = TcpListener::bind("127.0.0.1:0").unwrap();
        let plain_port = plain.local_addr().unwrap().port();
        let (port, roots, server) = https_once(format!(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{plain_port}/model.ckpt\r\n\
             Content-Length: 0\r\n\r\n"
        ));
        let agent = ureq::Agent::new_with_config(
            Tls::default()
                .agent_config(Duration::from_secs(5), roots)
                .unwrap()
                .build(),
        );
        let dir =
            std::env::temp_dir().join(format!("omnifrog-tls-redirect-{}", std::process::id()));
        let err = crate::download::fetch_with(
            &agent,
            &format!("https://localhost:{port}/model.ckpt"),
            &dir.join("model.ckpt"),
            &|_| {},
        )
        .unwrap_err();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.to_string().contains("https only"), "{err}");
        assert!(untouched(&plain));
        // The first hop itself went over the hybrid group and a 256-bit suite.
        let (group, suite) = server.join().unwrap();
        assert_eq!(group, "X25519MLKEM768");
        assert_eq!(suite, "TLS13_AES_256_GCM_SHA384");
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
            let got = crate::download::open(&agent, url)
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

    #[test]
    fn connecting_has_a_budget_of_its_own() {
        let config = Tls::default()
            .agent_config(Duration::from_secs(60 * 60 * 6), RootCerts::WebPki)
            .unwrap()
            .build();
        assert_eq!(config.timeouts().connect, Some(CONNECT_TIMEOUT));
        assert_eq!(
            config.timeouts().global,
            Some(Duration::from_secs(60 * 60 * 6))
        );
    }
}
