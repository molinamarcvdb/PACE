//! TCP transport: each privatiser runs in its own process, and the server reaches it over a
//! socket with length-prefixed bincode frames. `RemoteMember` implements the same
//! `MemberApi` as an in-process `Member`, so a networked release runs the identical server
//! logic. `Link` is a user-space link emulator (one-way delay and a rate limit per direction),
//! the job Toxiproxy or `tc netem` would do, placed between the server and one member.

use crate::crypto::Hash;
use crate::protocol::*;
use crate::server::MemberApi;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Serialize, Deserialize)]
pub enum Request {
    Admit(BufferProposal),
    Noise(Certificate<BufferCert>),
    VoteNoise(Vec<Arc<Input>>),
    Check(Vec<Arc<Input>>, Certificate<NoiseListCert>),
    DealMasks(Hash, u64),
    VoteDealers(Hash, Vec<MaskDeal>),
    PerInput(Hash, Vec<MaskDeal>, Certificate<DealerSetCert>),
    Exclude(Vec<MisfitEvidence>),
    Prepare(ReleaseRecord, u64),
    PrepareWith(ReleaseRecord, u64, Option<Certificate<PrepareCert>>, Option<RecordInputs>),
    Finalize(Hash, Certificate<CommitCert>),
    CatchUp(ReleaseRecord, Certificate<CommitCert>, Option<RecordInputs>),
    Commit(ReleaseRecord, Certificate<PrepareCert>),
    CommitWith(ReleaseRecord, Certificate<PrepareCert>, RecordInputs),
    EnterView(u64),
    VoteStatus,
    Pending,
    Open(Hash, Certificate<CommitCert>),
    State,
    Successor,
    Sigma,
    Shutdown,
}

#[derive(Serialize, Deserialize)]
pub enum Response {
    Vote(Vote),
    Noise(Arc<Input>),
    /// Check values, with the member's expected successor state and noise multiplier, which a
    /// deployment's server learns from the same round instead of asking separately.
    Check(CheckValue, Option<Hash>, Option<u64>),
    Deal(MaskDeal),
    PerInput(PerInputValues),
    Done,
    Opening(Option<OpeningResponse>),
    Hash(Hash),
    MaybeHash(Option<Hash>),
    MaybeU64(Option<u64>),
    VoteStatus(u64, bool),
    Pending(Option<PendingCommit>),
    Refused(String),
}

/// Writes one frame; returns its size on the wire.
pub fn send<T: Serialize>(w: &mut impl Write, v: &T) -> io::Result<u64> {
    let body = bincode::serialize(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    w.write_all(&(body.len() as u64).to_be_bytes())?;
    w.write_all(&body)?;
    w.flush()?;
    Ok(body.len() as u64 + 8)
}

/// Largest accepted frame: a full-admission proposal of 200 uploads of 10^6 parameters is ~3 GiB.
pub const MAX_FRAME: u64 = 4 << 30;

/// Reads one frame; returns the value and its size on the wire.
pub fn recv<T: DeserializeOwned>(r: &mut impl Read) -> io::Result<(T, u64)> {
    let mut len = [0u8; 8];
    r.read_exact(&mut len)?;
    let n = u64::from_be_bytes(len);
    // A frame's length comes from the peer: cap it, and grow the buffer only as bytes arrive.
    if n > MAX_FRAME { return Err(io::Error::new(io::ErrorKind::InvalidData, "frame too large")); }
    let mut body = Vec::new();
    r.take(n).read_to_end(&mut body)?;
    if body.len() as u64 != n { return Err(io::ErrorKind::UnexpectedEof.into()); }
    let v = bincode::deserialize(&body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok((v, n + 8))
}

fn refused<T>(r: Result<T, Refusal>, ok: impl FnOnce(T) -> Response) -> Response {
    match r { Ok(v) => ok(v), Err(e) => Response::Refused(format!("{e:?}")) }
}

/// Serves one member over one connection until the server sends `Shutdown`.
pub fn serve(member: &mut Member, stream: TcpStream) -> io::Result<()> {
    stream.set_nodelay(true)?;
    let mut r = BufReader::with_capacity(1 << 20, stream.try_clone()?);
    let mut w = BufWriter::with_capacity(1 << 20, stream);
    loop {
        // The server closing the connection between requests ends the session.
        let (req, _): (Request, u64) = match recv(&mut r) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            other => other?,
        };
        let resp = match req {
            Request::Admit(p) => refused(member.admit(&p), Response::Vote),
            Request::Noise(c) => refused(member.contribute_noise(&c), Response::Noise),
            Request::VoteNoise(n) => refused(member.vote_noise(&n), Response::Vote),
            Request::Check(n, c) => refused(member.check_values(&n, &c), |v| Response::Check(v, member.expected_successor(), member.admitted_sigma())),
            Request::DealMasks(nd, n) => refused(member.deal_fallback_masks(&nd, n as usize), Response::Deal),
            Request::VoteDealers(nd, d) => refused(member.vote_dealers(&nd, &d), Response::Vote),
            Request::PerInput(nd, d, c) => refused(member.per_input_values(&nd, &d, &c), Response::PerInput),
            Request::Exclude(e) => refused(member.exclude_noise(&e), |_| Response::Done),
            Request::Prepare(rec, view) => refused(member.prepare_in(&rec, view), Response::Vote),
            Request::PrepareWith(rec, view, j, inputs) => refused(member.prepare_with(&rec, view, j.as_ref(), inputs.as_ref()), Response::Vote),
            Request::Finalize(h, c) => refused(member.finalize(&h, &c), |_| Response::Done),
            Request::CatchUp(rec, c, inputs) => refused(member.catch_up(&rec, &c, inputs.as_ref()), |_| Response::Done),
            Request::Commit(rec, c) => refused(member.commit(&rec, &c), Response::Vote),
            Request::CommitWith(rec, c, inputs) => refused(member.commit_with(&rec, &c, Some(&inputs)), Response::Vote),
            Request::EnterView(view) => { member.enter_view(view); Response::Done }
            Request::VoteStatus => { let (v, voted) = member.vote_status(); Response::VoteStatus(v, voted) }
            Request::Pending => Response::Pending(member.pending_commit()),
            Request::Open(h, c) => refused(member.open(&h, &c), Response::Opening),
            Request::State => Response::Hash(member.state),
            Request::Successor => Response::MaybeHash(member.expected_successor()),
            Request::Sigma => Response::MaybeU64(member.admitted_sigma()),
            Request::Shutdown => { send(&mut w, &Response::Done)?; return Ok(()); }
        };
        send(&mut w, &resp)?;
    }
}

/// The server's handle on a member process. Counts the bytes it sends and receives.
pub struct RemoteMember {
    r: BufReader<TcpStream>,
    w: BufWriter<TcpStream>,
    pub sent: u64,
    pub received: u64,
    state: Option<Hash>,
    successor: Option<Hash>,
    sigma: Option<u64>,
    /// The member's view and whether it has voted in it, tracked from this server's own
    /// requests so that steady-state releases need no extra round trip.
    view_status: Option<(u64, bool)>,
    /// The record this member last committed, until this server has shown it the commit
    /// certificate: the member then starts the next state in view 0.
    locked: Option<Hash>,
    /// Digest admission: forward each input without its vector and with only this member's envelope.
    pub digest_admission: Option<u64>,
}

impl RemoteMember {
    pub fn connect(addr: &str) -> io::Result<Self> {
        let deadline = Instant::now() + Duration::from_secs(60);
        let stream = loop {
            match TcpStream::connect(addr) {
                Ok(s) => break s,
                Err(e) if Instant::now() < deadline => { let _ = e; thread::sleep(Duration::from_millis(100)); }
                Err(e) => return Err(e),
            }
        };
        stream.set_nodelay(true)?;
        Ok(RemoteMember { r: BufReader::with_capacity(1 << 20, stream.try_clone()?),
                          w: BufWriter::with_capacity(1 << 20, stream), sent: 0, received: 0,
                          state: None, successor: None, sigma: None, view_status: None, locked: None, digest_admission: None })
    }

    fn call(&mut self, req: &Request) -> Response {
        // A member that is offline or misbehaves on the wire counts as refusing.
        match send(&mut self.w, req) {
            Ok(n) => self.sent += n,
            Err(e) => return Response::Refused(format!("transport: {e}")),
        }
        match recv(&mut self.r) {
            Ok((resp, n)) => { self.received += n; resp }
            Err(e) => Response::Refused(format!("transport: {e}")),
        }
    }

    pub fn shutdown(&mut self) { let _ = self.call(&Request::Shutdown); }

    /// A verified commit certificate for the locked record starts the next state in view 0.
    fn unlock(&mut self, record: &Hash) {
        if self.locked == Some(*record) {
            self.locked = None;
            self.view_status = Some((0, false));
        }
    }

    fn strip(&self, n: &[Arc<Input>]) -> Vec<Arc<Input>> {
        match self.digest_admission {
            Some(j) => n.iter().map(|x| Arc::new(x.for_member(j))).collect(),
            None => n.to_vec(),
        }
    }
}

impl MemberApi for RemoteMember {
    fn admit(&mut self, p: &BufferProposal) -> Result<Vote, Refusal> {
        let p = match self.digest_admission {
            Some(j) => BufferProposal { uploads: p.uploads.iter().map(|u| Arc::new(u.for_member(j))).collect(), ..p.clone() },
            None => p.clone(),
        };
        match self.call(&Request::Admit(p)) { Response::Vote(v) => Ok(v), _ => Err(Refusal::Remote) }
    }
    fn contribute_noise(&mut self, c: &Certificate<BufferCert>) -> Result<Arc<Input>, Refusal> {
        match self.call(&Request::Noise(c.clone())) { Response::Noise(x) => Ok(x), _ => Err(Refusal::Remote) }
    }
    fn vote_noise(&mut self, n: &[Arc<Input>]) -> Result<Vote, Refusal> {
        let n = self.strip(n);
        match self.call(&Request::VoteNoise(n)) { Response::Vote(v) => Ok(v), _ => Err(Refusal::Remote) }
    }
    fn check_values(&mut self, n: &[Arc<Input>], c: &Certificate<NoiseListCert>) -> Result<CheckValue, Refusal> {
        let n = self.strip(n);
        match self.call(&Request::Check(n, c.clone())) {
            Response::Check(v, succ, sigma) => { self.successor = succ; self.sigma = sigma; Ok(v) }
            _ => Err(Refusal::Remote)
        }
    }
    fn deal_fallback_masks(&mut self, nd: &Hash, n: usize) -> Result<MaskDeal, Refusal> {
        match self.call(&Request::DealMasks(*nd, n as u64)) { Response::Deal(d) => Ok(d), _ => Err(Refusal::Remote) }
    }
    fn vote_dealers(&mut self, nd: &Hash, d: &[MaskDeal]) -> Result<Vote, Refusal> {
        match self.call(&Request::VoteDealers(*nd, d.to_vec())) { Response::Vote(v) => Ok(v), _ => Err(Refusal::Remote) }
    }
    fn per_input_values(&mut self, nd: &Hash, d: &[MaskDeal], c: &Certificate<DealerSetCert>) -> Result<PerInputValues, Refusal> {
        match self.call(&Request::PerInput(*nd, d.to_vec(), c.clone())) { Response::PerInput(v) => Ok(v), _ => Err(Refusal::Remote) }
    }
    fn exclude_noise(&mut self, e: &[MisfitEvidence]) -> Result<(), Refusal> {
        match self.call(&Request::Exclude(e.to_vec())) { Response::Done => Ok(()), _ => Err(Refusal::Remote) }
    }
    fn prepare_in(&mut self, r: &ReleaseRecord, view: u64) -> Result<Vote, Refusal> {
        match self.call(&Request::Prepare(r.clone(), view)) {
            Response::Vote(v) => { self.view_status = Some((view, true)); Ok(v) }
            _ => { self.view_status = None; Err(Refusal::Remote) }
        }
    }
    fn prepare_with(&mut self, r: &ReleaseRecord, view: u64, j: Option<&Certificate<PrepareCert>>, inputs: Option<&RecordInputs>) -> Result<Vote, Refusal> {
        match self.call(&Request::PrepareWith(r.clone(), view, j.cloned(), inputs.cloned())) {
            Response::Vote(v) => { self.view_status = Some((view, true)); Ok(v) }
            _ => { self.view_status = None; Err(Refusal::Remote) }
        }
    }
    fn catch_up(&mut self, r: &ReleaseRecord, c: &Certificate<CommitCert>, inputs: Option<&RecordInputs>) -> Result<(), Refusal> {
        match self.call(&Request::CatchUp(r.clone(), c.clone(), inputs.cloned())) {
            Response::Done => { self.state = Some(r.successor); self.locked = None; self.view_status = Some((0, false)); Ok(()) }
            _ => { self.state = None; self.view_status = None; Err(Refusal::Remote) }
        }
    }
    fn finalize(&mut self, r: &Hash, c: &Certificate<CommitCert>) -> Result<(), Refusal> {
        match self.call(&Request::Finalize(*r, c.clone())) {
            Response::Done => { self.unlock(r); Ok(()) }
            _ => { self.view_status = None; Err(Refusal::Remote) }
        }
    }
    /// Sends the record alone first. Only a member that no longer holds the buffer needs the
    /// inputs, so they cross the link only after a refusal.
    fn commit_with(&mut self, r: &ReleaseRecord, c: &Certificate<PrepareCert>, inputs: Option<&RecordInputs>) -> Result<Vote, Refusal> {
        let mut resp = self.call(&Request::Commit(r.clone(), c.clone()));
        if let (Response::Refused(_), Some(inp)) = (&resp, inputs) {
            resp = self.call(&Request::CommitWith(r.clone(), c.clone(), inp.clone()));
        }
        match resp {
            Response::Vote(v) => {
                self.state = Some(r.successor);
                self.locked = Some(r.digest());
                self.view_status = None;
                Ok(v)
            }
            _ => { self.state = None; self.view_status = None; Err(Refusal::Remote) }
        }
    }
    fn enter_view(&mut self, view: u64) {
        if matches!(self.view_status, Some((v, _)) if view <= v) { return; }
        let _ = self.call(&Request::EnterView(view));
        self.view_status = None;
    }
    fn vote_status(&mut self) -> (u64, bool) {
        if let Some(s) = self.view_status { return s; }
        let s = match self.call(&Request::VoteStatus) { Response::VoteStatus(v, voted) => (v, voted), _ => (0, false) };
        self.view_status = Some(s);
        s
    }
    fn pending_commit(&mut self) -> Option<PendingCommit> {
        match self.call(&Request::Pending) { Response::Pending(p) => p, _ => None }
    }
    fn open(&mut self, r: &Hash, c: &Certificate<CommitCert>) -> Result<Option<OpeningResponse>, Refusal> {
        match self.call(&Request::Open(*r, c.clone())) {
            Response::Opening(v) => { self.unlock(r); Ok(v) }
            _ => Err(Refusal::Remote)
        }
    }
    /// Cached after each commit; asked once at connection time.
    fn state(&mut self) -> Hash {
        if let Some(h) = self.state { return h; }
        let h = match self.call(&Request::State) { Response::Hash(h) => h, _ => panic!("state") };
        self.state = Some(h);
        h
    }
    fn expected_successor(&mut self) -> Option<Hash> {
        if self.successor.is_some() { return self.successor; }
        match self.call(&Request::Successor) { Response::MaybeHash(h) => h, _ => None }
    }
    fn admitted_sigma(&mut self) -> Option<u64> {
        if self.sigma.is_some() { return self.sigma; }
        match self.call(&Request::Sigma) { Response::MaybeU64(s) => s, _ => None }
    }
}

/// Link parameters: one-way propagation delay and a rate limit in each direction.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LinkSpec { pub delay_ms: f64, pub mbit_per_s: f64 }

/// Forwards bytes from `from` to `to` so that each chunk leaves `delay` after it arrived and
/// no faster than the rate: chunk k departs at max(arrival_k + delay, departure_{k-1} + size_k/rate).
fn shape(mut from: TcpStream, mut to: TcpStream, spec: LinkSpec) {
    let (tx, rx) = mpsc::channel::<(Instant, Vec<u8>)>();
    let reader = thread::spawn(move || {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            match from.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => if tx.send((Instant::now(), buf[..n].to_vec())).is_err() { break },
            }
        }
    });
    let delay = Duration::from_secs_f64(spec.delay_ms / 1e3);
    let bytes_per_s = spec.mbit_per_s * 1e6 / 8.0;
    let mut free_at = Instant::now();
    let mut queue: VecDeque<(Instant, Vec<u8>)> = VecDeque::new();
    loop {
        if queue.is_empty() {
            match rx.recv() { Ok(x) => queue.push_back(x), Err(_) => break }
        }
        while let Ok(x) = rx.try_recv() { queue.push_back(x); }
        let (arrived, chunk) = queue.pop_front().unwrap();
        let serialisation = Duration::from_secs_f64(chunk.len() as f64 / bytes_per_s);
        let depart = (arrived + delay).max(free_at) + serialisation;
        let now = Instant::now();
        if depart > now { thread::sleep(depart - now); }
        free_at = depart;
        if to.write_all(&chunk).is_err() { break; }
    }
    let _ = to.shutdown(std::net::Shutdown::Write);
    let _ = reader.join();
}

/// A link emulator listening on `listen` and forwarding to `target`, shaping both directions.
pub fn run_link(listen: &str, target: &str, spec: LinkSpec) -> io::Result<()> {
    let l = TcpListener::bind(listen)?;
    let (client, _) = l.accept()?;
    let server = loop {
        match TcpStream::connect(target) { Ok(s) => break s, Err(_) => thread::sleep(Duration::from_millis(100)) }
    };
    client.set_nodelay(true)?;
    server.set_nodelay(true)?;
    let (c2, s2) = (client.try_clone()?, server.try_clone()?);
    let up = thread::spawn(move || shape(client, server, spec));
    let down = thread::spawn(move || shape(s2, c2, spec));
    let _ = up.join();
    let _ = down.join();
    Ok(())
}
