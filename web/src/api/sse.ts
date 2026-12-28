import { create } from "zustand";
import type { AssetDTO, EventMap, JobPublicDTO, ProjectDTO, ProviderStatusDTO,
  PublishCapabilitiesDTO, PublishAccountPublicDTO, PublishJobPublicDTO } from "./types";
import { api } from "./client";

interface StudioState {
  publishCapabilities: PublishCapabilitiesDTO | null;
  publishAccounts: Record<string, PublishAccountPublicDTO>;
  deletedAccountIds: ReadonlySet<string>;
  deletedJobIds: ReadonlySet<string>;
  deletedProjectIds: ReadonlySet<string>;
  publishJobs: Record<string, PublishJobPublicDTO>;
  projects: Record<string, ProjectDTO>;
  jobs: Record<string, JobPublicDTO>;
  assets: Record<string, AssetDTO>;
  provider_status: ProviderStatusDTO | null;
  ready: boolean;
  connected: boolean;
  reset: () => void;
}

const empty = () => ({
  publishCapabilities: null, publishAccounts: {}, publishJobs: {},
  deletedAccountIds: new Set<string>(), deletedJobIds: new Set<string>(), deletedProjectIds: new Set<string>(),
  projects: {}, jobs: {}, assets: {}, provider_status: null,
  ready: false, connected: false,
});

export const useStudioStore = create<StudioState>(set => ({
  ...empty(), reset: () => set(empty()),
}));

function index<T extends { id: string }>(items: T[]): Record<string,T> {
  return Object.fromEntries(items.map(item => [item.id, item]));
}

function without<T>(items: Record<string,T>, id: string) {
  const next = { ...items };
  delete next[id];
  return next;
}

const set = useStudioStore.setState;

function mergeRevision<T extends { id: string; state_revision: number }>(items: Record<string,T>, item: T) {
  if (items[item.id]?.state_revision >= item.state_revision) return items;
  return { ...items, [item.id]: item };
}

const apply: { [K in keyof EventMap]: (payload: EventMap[K]) => void } = {
  snapshot: ({ projects, assets, jobs, provider_status, publish_capabilities, publish_accounts, publish_jobs }) =>
    set({
      publishCapabilities: publish_capabilities ?? null,
      publishAccounts: index(publish_accounts ?? []),
      deletedAccountIds: new Set<string>(),
      deletedJobIds: new Set<string>(),
      deletedProjectIds: new Set<string>(),
      publishJobs: index(publish_jobs ?? []),
      projects: index(projects), assets: index(assets), jobs: index(jobs),
      provider_status, ready: true, connected: true,
    }),
  "job.updated": ({ job }) => set(state => {
    if (state.deletedJobIds.has(job.id) || state.deletedProjectIds.has(job.project_id)) return state;
    const current = state.jobs[job.id];
    if (current && current.state_revision >= job.state_revision) return state;
    return { jobs: { ...state.jobs, [job.id]: job } };
  }),
  "publish.updated": ({ publish_job }) => set(state => (
    state.deletedJobIds.has(publish_job.source_job_id) || state.deletedProjectIds.has(publish_job.project_id)
      ? state
      : { publishJobs: mergeRevision(state.publishJobs, publish_job) }
  )),
  // Deletions have no revision. Ignore delayed updates for unlinked IDs until the next snapshot.
  "publish_account.updated": ({ account }) => set(state => state.deletedAccountIds.has(account.id)
    ? state : { publishAccounts: mergeRevision(state.publishAccounts, account) }),
  "publish_account.deleted": ({ account_id }) => set(state => ({
    publishAccounts: without(state.publishAccounts, account_id),
    deletedAccountIds: new Set(state.deletedAccountIds).add(account_id),
  })),
  "job.deleted": ({ job_id }) => set(state => ({
    jobs: without(state.jobs, job_id),
    deletedJobIds: new Set(state.deletedJobIds).add(job_id),
    publishJobs: index(Object.values(state.publishJobs).filter(item => item.source_job_id !== job_id)),
  })),
  "project.updated": ({ project }) => set(state => state.deletedProjectIds.has(project.id)
    ? state : { projects: { ...state.projects, [project.id]: project } }),
  "project.deleted": ({ project_id }) => set(state => ({
    deletedProjectIds: new Set(state.deletedProjectIds).add(project_id),
    publishJobs: index(Object.values(state.publishJobs).filter(item => item.project_id !== project_id)),
    projects: without(state.projects, project_id),
    assets: index(Object.values(state.assets).filter(item => item.project_id !== project_id)),
    jobs: index(Object.values(state.jobs).filter(item => item.project_id !== project_id)),
  })),
  "asset.updated": event => set(state => ({
    assets: event.action === "deleted"
      ? without(state.assets, event.asset_id)
      : { ...state.assets, [event.asset.id]: event.asset },
  })),
  "provider.status": ({ provider_status }) => set({ provider_status }),
  ping: () => {},
};

export function subscribe() {
  let disposed = false;
  let stream: EventSource;
  let retry: number | undefined;

  function connect() {
    const source = new EventSource("/api/events");
    stream = source;
    function listen<K extends keyof EventMap>(type: K) {
      source.addEventListener(type, event => {
        if (disposed || stream !== source) return;
        const payload: EventMap[K] = JSON.parse((event as MessageEvent).data);
        apply[type](payload);
      });
    }
    for (const type of Object.keys(apply) as Array<keyof EventMap>) listen(type);
    source.addEventListener("error", () => {
      if (disposed || stream !== source) return;
      set({ connected: false });
      // Native EventSource honors the server's retry interval and reconnects
      // with a full snapshot. HTTP errors such as 401 can permanently close it.
      if (source.readyState === EventSource.CLOSED && retry === undefined) {
        retry = window.setTimeout(async () => {
          const auth = await api.me().catch(() => null);
          if (disposed) return;
          retry = undefined;
          if (auth?.auth_required && !auth.authenticated) {
            window.dispatchEvent(new Event("vf:unauthorized"));
          } else connect();
        }, 3000);
      }
    });
  }
  connect();
  return () => {
    disposed = true;
    window.clearTimeout(retry);
    stream.close();
    set({ connected: false });
  };
}
