import type * as T from "./types";

export class ApiError extends Error {
  constructor(public readonly status: number, public readonly body: T.ErrorResponse) {
    super(body.error);
    this.name = "ApiError";
  }
}

const id = encodeURIComponent;
const projectPath = (value: string) => "/projects/" + id(value);
const jobPath = (value: string) => "/jobs/" + id(value);
const assetPath = (value: string) => "/assets/" + id(value);
const boardPath = (value: string) => "/storyboards/" + id(value);
const douyinPath = (jobId: string) => jobPath(jobId) + "/publish/douyin";
const loginSessions = "/publish/douyin/login-sessions";
const accountPath = (value: string) => "/publish/accounts/" + id(value);
const publishPath = (value: string) => "/publish/jobs/" + id(value);

function query(values?: object) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(values ?? {})) {
    if (value !== undefined) params.set(key, String(value));
  }
  return params.size ? "?" + params : "";
}

async function request<R>(path: string, method = "GET", payload?: object, expected = 200): Promise<R> {
  const init: RequestInit = { method, credentials: "same-origin" };
  if (payload instanceof FormData) init.body = payload;
  else if (payload !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(payload);
  }
  const response = await fetch("/api" + path, init);
  if (response.status === 401 && !path.startsWith("/auth/")) {
    window.dispatchEvent(new Event("vf:unauthorized"));
  }
  const result = await response.json();
  if (!response.ok) throw new ApiError(response.status, result);
  if (response.status !== expected) throw new Error("HTTP " + response.status);
  if (response.status === 202 && !isAcceptedResponse(result)) {
    throw new Error("Invalid admission response");
  }
  return result;
}

const remove = (path: string) => request<T.OkResponse>(path, "DELETE");

function hex(bytes: Uint8Array) {
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

export function uuid(): T.UUIDv4 {
  // randomUUID requires a secure context. getRandomValues also works on plain HTTP.
  if (crypto.randomUUID) return crypto.randomUUID().toLowerCase();
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const raw = hex(bytes);
  return [raw.slice(0, 8), raw.slice(8, 12), raw.slice(12, 16), raw.slice(16, 20), raw.slice(20)].join("-");
}

function canonical(value: unknown): string {
  return JSON.stringify(value, (_, entry) => {
    if (entry === null || typeof entry !== "object" || Array.isArray(entry)) return entry;
    return Object.fromEntries(Object.keys(entry).sort().map(key => [key, entry[key]]));
  });
}

interface PendingAdmission {
  request_id: T.UUIDv4;
  uncertain: boolean;
}

const admissions = new Map<string, PendingAdmission>();
const inFlight = new Map<string, Promise<T.AcceptedResponse>>();

function isAcceptedResponse(body: Partial<T.AcceptedResponse> | null): body is T.AcceptedResponse {
  return body?.ok === true && Array.isArray(body.job_ids) && body.job_ids.length > 0
    && body.job_ids.every(id => typeof id === "string" && id.trim().length > 0);
}

function isDeterministicRejection({status, body}: ApiError, uncertain: boolean) {
  if (body?.ok !== false) return false;
  if (uncertain) return status === 422 || (status === 409 && body.code === "IDEMPOTENCY_CONFLICT");
  return [400, 403, 404, 409, 413, 422].includes(status);
}

async function postAdmission<R>(path: string, body: object, expected: 200 | 202,
  admission: PendingAdmission, retire: () => void): Promise<R> {
  try {
    const result = await request<R>(path, "POST", body, expected);
    if (expected === 202) retire();
    return result;
  } catch (error) {
    // A login interruption tells us nothing about any earlier attempt.
    if (error instanceof ApiError && error.status === 401) throw error;
    if (error instanceof ApiError && isDeterministicRejection(error, admission.uncertain)) retire();
    else admission.uncertain = true;
    throw error;
  }
}

async function submitAdmission(identity: string, path: string, body: object, validateFresh?: () => void) {
  // P1-R6-01: Derive admission storage key via digestBytes (crypto.subtle OR IncrementalSha256 fallback)
  // so plain HTTP deployments ALSO persist admission UUIDs across reloads!
  const key = "vf:admission:" + await digestBytes([new TextEncoder().encode(identity)]);
  let admission = admissions.get(key);
  if (!admission) {
    let stored: string | null = null;
    try {
      // A reload may have interrupted a committed request. Persist only its ID.
      stored = sessionStorage.getItem(key);
    } catch {
      // A blocked or full sessionStorage still allows same-page retries.
    }
    if (stored) admission = { request_id: stored, uncertain: true };
    else {
      // A moving time window must never prevent replay of an earlier admission.
      validateFresh?.();
      admission = { request_id: uuid(), uncertain: false };
      try { sessionStorage.setItem(key, admission.request_id); } catch { /* Storage may be blocked. */ }
    }
    admissions.set(key, admission);
  }
  return postAdmission<T.AcceptedResponse>(path, { ...body, request_id: admission.request_id }, 202, admission, () => {
    admissions.delete(key);
    try { sessionStorage.removeItem(key); } catch { /* Storage may be blocked. */ }
  });
}

type AdmissionInput<R> = R extends unknown ? Omit<R, "request_id"> : never;

function admit(path: string, body: object, validateFresh?: () => void) {
  // Join before hashing so even a fast response cannot race a second digest.
  const identity = canonical(["POST", "/api" + path, body]);
  const pending = inFlight.get(identity);
  if (pending) return pending;
  const attempt = submitAdmission(identity, path, body, validateFresh).finally(() => inFlight.delete(identity));
  inFlight.set(identity, attempt);
  return attempt;
}

type ImageUpload = T.ImageUploadJSON | { file: File; role: "character" | "scene"; name: string };

function uploadAsset(projectId: string | null, input: ImageUpload) {
  const path = (projectId === null ? "" : projectPath(projectId)) + "/assets";
  if ("image_base64" in input) return request<T.AssetDTO>(path, "POST", input, 201);
  const form = new FormData();
  form.set("file", input.file);
  form.set("role", input.role);
  form.set("name", input.name);
  return request<T.AssetDTO>(path, "POST", form, 201);
}

export const CHUNK_SIZE = 3_145_728;
const HASH_SLICE_SIZE = 4 * 1024 * 1024;
type UploadMeta = Pick<T.DubPlan, "context" | "voice" | "locale" | "show_hud">;
interface UploadSession extends PendingAdmission {
  upload_id: string;
  next: number;
  pending?: Promise<T.AcceptedResponse>;
}

const uploads = new Map<string, UploadSession>();
const inFlightFileUploads = new WeakMap<File, Map<string, Promise<T.AcceptedResponse>>>();

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

class IncrementalSha256 {
  private readonly h = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  private readonly buf = new Uint8Array(64);
  private readonly w = new Uint32Array(64);
  private bufLen = 0;
  private totalBytes = 0;

  update(bytes: Uint8Array) {
    this.totalBytes += bytes.byteLength;
    let offset = 0;
    if (this.bufLen > 0) {
      const take = Math.min(64 - this.bufLen, bytes.byteLength);
      this.buf.set(bytes.subarray(0, take), this.bufLen);
      this.bufLen += take;
      offset += take;
      if (this.bufLen === 64) {
        this.compress(this.buf, 0);
        this.bufLen = 0;
      }
    }
    while (offset + 64 <= bytes.byteLength) {
      this.compress(bytes, offset);
      offset += 64;
    }
    if (offset < bytes.byteLength) {
      this.buf.set(bytes.subarray(offset), 0);
      this.bufLen = bytes.byteLength - offset;
    }
  }

  private compress(block: Uint8Array, off: number) {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      w[i] = ((block[j] << 24) | (block[j + 1] << 16) | (block[j + 2] << 8) | block[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = this.h[0], b = this.h[1], c = this.h[2], d = this.h[3];
    let e = this.h[4], f = this.h[5], g = this.h[6], h = this.h[7];
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    this.h[0] = (this.h[0] + a) >>> 0; this.h[1] = (this.h[1] + b) >>> 0;
    this.h[2] = (this.h[2] + c) >>> 0; this.h[3] = (this.h[3] + d) >>> 0;
    this.h[4] = (this.h[4] + e) >>> 0; this.h[5] = (this.h[5] + f) >>> 0;
    this.h[6] = (this.h[6] + g) >>> 0; this.h[7] = (this.h[7] + h) >>> 0;
  }

  digestHex(): string {
    const bitLenHi = Math.floor(this.totalBytes / 0x20000000) >>> 0;
    const bitLenLo = (this.totalBytes * 8) >>> 0;
    this.buf[this.bufLen++] = 0x80;
    if (this.bufLen > 56) {
      this.buf.fill(0, this.bufLen, 64);
      this.compress(this.buf, 0);
      this.bufLen = 0;
    }
    this.buf.fill(0, this.bufLen, 56);
    const dv = new DataView(this.buf.buffer);
    dv.setUint32(56, bitLenHi, false);
    dv.setUint32(60, bitLenLo, false);
    this.compress(this.buf, 0);
    const out = new Uint8Array(32);
    const outDv = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) outDv.setUint32(i * 4, this.h[i], false);
    return hex(out);
  }
}

async function readSliceBytes(blob: Blob): Promise<Uint8Array<ArrayBuffer>> {
  if (typeof blob.arrayBuffer === "function") return new Uint8Array(await blob.arrayBuffer());
  if (typeof FileReader !== "undefined") {
    const buffer = await new Promise<ArrayBuffer>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as ArrayBuffer);
      reader.onerror = () => reject(reader.error ?? new Error("Failed to read file slice"));
      reader.readAsArrayBuffer(blob);
    });
    return new Uint8Array(buffer);
  }
  return new Uint8Array(await new Response(blob).arrayBuffer());
}

async function digestBytes(chunks: Uint8Array[]): Promise<string> {
  if (crypto.subtle) {
    let total = 0;
    for (const chunk of chunks) total += chunk.byteLength;
    const merged = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return hex(new Uint8Array(await crypto.subtle.digest("SHA-256", merged)));
  }
  const hasher = new IncrementalSha256();
  for (const chunk of chunks) hasher.update(chunk);
  return hasher.digestHex();
}

async function fingerprintFile(file: File): Promise<string> {
  // P1-R5-01: Fingerprint ALL bytes incrementally in O(1) memory regardless of file size.
  const metaChunk = new TextEncoder().encode(canonical([file.name, file.size]));
  if (crypto.subtle) {
    let chain = new Uint8Array(await crypto.subtle.digest("SHA-256", metaChunk));
    const stepBuf = new Uint8Array(32 + 8 + 32);
    const stepDv = new DataView(stepBuf.buffer);
    let sliceIndex = 0;
    for (let offset = 0; offset < file.size; offset += HASH_SLICE_SIZE) {
      const sliceBytes = await readSliceBytes(file.slice(offset, Math.min(file.size, offset + HASH_SLICE_SIZE)));
      const sliceDigest = new Uint8Array(await crypto.subtle.digest("SHA-256", sliceBytes));
      stepBuf.set(chain, 0);
      stepDv.setUint32(32, sliceIndex >>> 0, false);
      stepDv.setUint32(36, sliceBytes.byteLength >>> 0, false);
      stepBuf.set(sliceDigest, 40);
      chain = new Uint8Array(await crypto.subtle.digest("SHA-256", stepBuf));
      sliceIndex += 1;
    }
    return hex(chain);
  }
  const hasher = new IncrementalSha256();
  hasher.update(metaChunk);
  for (let offset = 0; offset < file.size; offset += HASH_SLICE_SIZE) {
    hasher.update(await readSliceBytes(file.slice(offset, Math.min(file.size, offset + HASH_SLICE_SIZE))));
  }
  return hasher.digestHex();
}

function loadStoredUpload(storageKey: string): UploadSession | undefined {
  try {
    const raw = sessionStorage.getItem(storageKey);
    if (!raw) return undefined;
    const parsed = JSON.parse(raw) as Partial<{ upload_id: string; request_id: string }>;
    if (typeof parsed.upload_id === "string" && parsed.upload_id.trim()
      && typeof parsed.request_id === "string" && parsed.request_id.trim()) {
      return { upload_id: parsed.upload_id, request_id: parsed.request_id, uncertain: true, next: 0 };
    }
  } catch {
    // Storage may be blocked or corrupted.
  }
  return undefined;
}

function saveStoredUpload(storageKey: string, session: UploadSession) {
  try {
    sessionStorage.setItem(storageKey, JSON.stringify({
      upload_id: session.upload_id,
      request_id: session.request_id,
    }));
  } catch {
    // Storage may be blocked or full.
  }
}

async function runUpload(
  path: string,
  file: File,
  fields: Record<string, string>,
  onProgress?: (fraction: number) => void,
) {
  // P1-R4-08: Content-based key + sessionStorage persistence preserve upload_id/request_id across file reselection & re-login.
  const fileHash = await fingerprintFile(file);
  const identity = canonical([path, fields, fileHash]);
  const storageKey = "vf:upload:" + await digestBytes([new TextEncoder().encode(identity)]);
  let session = uploads.get(storageKey);
  if (!session) {
    session = loadStoredUpload(storageKey) ?? { upload_id: uuid(), request_id: uuid(), uncertain: false, next: 0 };
    saveStoredUpload(storageKey, session);
    uploads.set(storageKey, session);
  }
  if (session.pending) return session.pending;
  const retire = () => {
    uploads.delete(storageKey);
    try { sessionStorage.removeItem(storageKey); } catch { /* Storage may be blocked. */ }
  };
  session.pending = sendChunks(path, file, fields, session, retire, onProgress);
  try {
    return await session.pending;
  } finally {
    session.pending = undefined;
  }
}

function upload(projectId: string, file: File, meta: UploadMeta, onProgress?: (fraction: number) => void) {
  if (!file.size) {
    return Promise.reject(new ApiError(422, { ok: false, code: "INVALID_MEDIA", error: "Empty video", details: {} }));
  }
  const path = projectPath(projectId) + "/dubbing/upload-chunk";
  const { context, voice, locale, show_hud } = meta;
  const fields = { context, voice, locale, show_hud: String(show_hud) };
  // Join synchronously before hashing so even a fast mock/network response cannot race a second digest.
  const syncKey = canonical([path, fields]);
  const fileMap = inFlightFileUploads.get(file) ?? new Map<string, Promise<T.AcceptedResponse>>();
  inFlightFileUploads.set(file, fileMap);
  const existing = fileMap.get(syncKey);
  if (existing) return existing;
  const attempt = runUpload(path, file, fields, onProgress).finally(() => {
    if (fileMap.get(syncKey) === attempt) fileMap.delete(syncKey);
  });
  fileMap.set(syncKey, attempt);
  return attempt;
}

async function sendChunks(path: string, file: File, fields: Record<string, string>, session: UploadSession,
  retireAdmission: () => void, onProgress?: (fraction: number) => void) {
  const total = Math.ceil(file.size / CHUNK_SIZE);
  for (let index = session.next; index < total; index++) {
    const data = new FormData();
    data.set("upload_id", session.upload_id);
    data.set("request_id", session.request_id);
    data.set("chunk_index", String(index));
    data.set("total_chunks", String(total));
    data.set("total_size", String(file.size));
    data.set("filename", file.name);
    const start = index * CHUNK_SIZE;
    data.set("chunk", file.slice(start, start + CHUNK_SIZE));
    if (index === 0) {
      for (const [name, value] of Object.entries(fields)) data.set(name, value);
    }
    if (index === total - 1) {
      const result = await postAdmission<T.AcceptedResponse>(path, data, 202, session, retireAdmission);
      onProgress?.(1);
      return result;
    }
    const receipt = await postAdmission<T.ChunkResponse>(path, data, 200, session, retireAdmission);
    session.next = index + 1;
    onProgress?.(receipt.received_bytes / file.size);
  }
  throw new Error("Invalid upload cursor");
}

// Omit any field containing a mask. Filtering individual entries out of an
// array would silently replace or clear the user's existing pool.
export function isMask(value: unknown) {
  return typeof value === "string" && value.trim() === "********";
}

function unmasked(input: object): object {
  return Object.fromEntries(Object.entries(input).flatMap(([key, value]) => {
    if (value === undefined || isMask(value) || (Array.isArray(value) && value.some(isMask))) return [];
    if (value && typeof value === "object" && !Array.isArray(value)) {
      const clean = unmasked(value);
      return Object.keys(clean).length ? [[key, clean]] : [];
    }
    return [[key, value]];
  }));
}

export const api = {
  me: () => request<T.AuthDTO>("/auth/me"),
  login: (token: string) => request<T.AuthDTO>("/auth/login", "POST", { token }),
  logout: () => request<T.AuthDTO>("/auth/logout", "POST", {}),
  health: () => request<{ ok: true; version: string }>("/health"),

  projects: (filters?: T.ProjectQuery) => request<T.ListResponse<T.ProjectDTO>>("/projects" + query(filters)),
  project: (projectId: string) => request<T.ProjectDTO>(projectPath(projectId)),
  createProject: (body: T.ProjectCreate) => request<T.ProjectDTO>("/projects", "POST", body, 201),
  patchProject: (projectId: string, body: T.ProjectPatch) => request<T.ProjectDTO>(projectPath(projectId), "PATCH", body),
  duplicateProject: (projectId: string, title: string) =>
    request<T.ProjectDTO>(projectPath(projectId) + "/duplicate", "POST", { title }, 201),
  deleteProject: (projectId: string) => remove(projectPath(projectId)),

  assets: (filters?: T.AssetQuery) => request<T.ListResponse<T.AssetDTO>>("/assets" + query(filters)),
  projectAssets: (projectId: string, filters?: T.ProjectAssetQuery) =>
    request<T.ListResponse<T.AssetDTO>>(projectPath(projectId) + "/assets" + query(filters)),
  uploadAsset,
  renameAsset: (assetId: string, name: string) => request<T.AssetDTO>(assetPath(assetId), "PATCH", { name }),
  references: (assetId: string) => request<T.ListResponse<T.AssetReferenceDTO>>(assetPath(assetId) + "/references"),
  promoteAsset: (assetId: string) => request<T.AssetDTO>(assetPath(assetId) + "/promote", "POST", {}),
  deleteAsset: (assetId: string) => remove(assetPath(assetId)),
  mediaUrl: (assetId: string) => "/api/media/" + id(assetId),

  preview: (projectId: string, body: T.PreviewRequest) =>
    request<T.PreviewResponse>(projectPath(projectId) + "/cinema/preview", "POST", body),
  storyboards: (projectId: string, status?: T.StoryboardDTO["status"]) =>
    request<T.ListResponse<T.StoryboardDTO>>(projectPath(projectId) + "/storyboards" + query({ status })),
  storyboard: (boardId: string) => request<T.StoryboardDTO>(boardPath(boardId)),
  patchStoryboard: (boardId: string, body: T.StoryboardPatch) =>
    request<T.StoryboardDTO>(boardPath(boardId), "PATCH", body),
  shoot: (projectId: string, body: AdmissionInput<T.ShootRequest>) =>
    admit(projectPath(projectId) + "/cinema/shoot", body),
  sequel: (jobId: string, body: AdmissionInput<T.SequelRequest>) => admit(jobPath(jobId) + "/sequel", body),
  resume: (jobId: string, body: AdmissionInput<T.ResumeRequest>) => admit(jobPath(jobId) + "/resume", body),
  upload,
  dubReview: (jobId: string, body: T.DubReviewRequest) =>
    request<T.JobPublicDTO>(jobPath(jobId) + "/dub-review", "PUT", body),
  dubRender: (jobId: string, body: AdmissionInput<T.DubRenderRequest>) => admit(jobPath(jobId) + "/dub-render", body),

  jobs: (filters?: T.JobQuery) => request<T.ListResponse<T.JobPublicDTO>>("/jobs" + query(filters)),
  job: (jobId: string) => request<T.JobPublicDTO>(jobPath(jobId)),
  deleteJob: (jobId: string) => remove(jobPath(jobId)),

  publishCapabilities: () => request<T.PublishCapabilitiesDTO>("/publish/capabilities"),
  publishAccounts: () => request<T.ListResponse<T.PublishAccountPublicDTO>>("/publish/accounts"),
  startDouyinLogin: (body: { label?: string; account_id?: string }) =>
    request<T.DouyinLoginSessionDTO>(loginSessions, "POST", body, 201),
  importDouyinSession: (body: { raw_session: string; label?: string; account_id?: string }) =>
    request<T.PublishAccountPublicDTO>("/publish/douyin/import-session", "POST", body),
  douyinLogin: (sessionId: string) => request<T.DouyinLoginSessionDTO>(loginSessions + "/" + id(sessionId)),
  cancelDouyinLogin: (sessionId: string) =>
    request<T.DouyinLoginSessionDTO>(loginSessions + "/" + id(sessionId) + "/cancel", "POST"),
  verifyPublishAccount: (accountId: string) =>
    request<T.PublishAccountPublicDTO>(accountPath(accountId) + "/verify", "POST"),
  deletePublishAccount: (accountId: string) =>
    request<T.OkResponse & { deleted_id: string }>(accountPath(accountId), "DELETE"),
  draftDouyinCopy: (jobId: string, media_revision: number) =>
    request<T.DouyinCopy & { writer_used: T.StoryboardDTO["writer_used"] }>(
      douyinPath(jobId) + "/draft-copy", "POST", { media_revision }),
  publishDouyin: (jobId: string, body: AdmissionInput<T.DouyinPublishRequest>) =>
    admit(douyinPath(jobId), body, () => {
      if (body.mode !== "scheduled") return;
      const leadMs = Date.parse(body.schedule_at ?? "") - Date.now();
      if (!Number.isFinite(leadMs) || leadMs < 125 * 60_000 || leadMs > 14 * 86_400_000) {
        throw new ApiError(422, { ok: false, code: "INVALID_SCHEDULE_TIME", error: "Invalid schedule time", details: {} });
      }
    }) as Promise<T.PublishAcceptedResponse>,
  publishJobs: (filters?: { project_id?: string; source_job_id?: string; limit?: number }) =>
    request<T.ListResponse<T.PublishJobPublicDTO>>("/publish/jobs" + query(filters)),
  publishJob: (publishId: string) => request<T.PublishJobPublicDTO>(publishPath(publishId)),
  cancelPublish: (publishId: string) => request<T.PublishJobPublicDTO>(publishPath(publishId) + "/cancel", "POST"),
  reconcilePublish: (publishId: string, body: { resolution: T.PublishResolution; note?: string }) =>
    request<T.PublishJobPublicDTO>(publishPath(publishId) + "/reconcile", "POST", body),

  settings: () => request<T.SettingsPublicDTO>("/settings"),
  saveSettings: (body: T.SettingsPut) => request<T.SettingsPublicDTO>("/settings", "PUT", unmasked(body)),
  testGemini: (body: T.GeminiTestRequest = {}) =>
    request<T.ProviderTestResponse>("/settings/test-gemini", "POST", unmasked(body)),
  testVideo: (body: T.VideoTestRequest = {}) =>
    request<T.ProviderTestResponse>("/settings/test-video-provider", "POST", unmasked(body)),
  clearGemini: () => request<T.SettingsPublicDTO>("/settings/clear-gemini", "POST", {}),
};
