import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import { subscribe, useStudioStore } from '../api/sse'
import type { DouyinLoginSessionDTO, EventMap, JobPublicDTO, ProjectDTO, PublishAccountPublicDTO,
  PublishCapabilitiesDTO, PublishJobPublicDTO, SnapshotPayload } from '../api/types'
import { Releases } from '../features/cinema/Releases'
import { DubbingProjectPage } from '../features/dubbing/DubbingProjectPage'
import { DouyinAccountPanel } from '../features/publish/DouyinAccountPanel'
import { DouyinPublishModal } from '../features/publish/DouyinPublishModal'
import { SettingsModal } from '../features/settings/SettingsModal'
import en from '../i18n/en-US'
import zh from '../i18n/zh-CN'

const now = '2026-12-27T13:10:00Z'
const caps: PublishCapabilitiesDTO = {
  douyin_enabled: true, auth_configured: true, effective_enabled: true, playwright_available: true,
  chromium_available: true, max_concurrency: 1, active_browser_sessions: 0, disabled_reason: null,
}
const disabled = { ...caps, effective_enabled: false, douyin_enabled: false, disabled_reason: 'FEATURE_DISABLED' } as const
const account: PublishAccountPublicDTO = {
  id: 'acc_1', platform: 'douyin', platform_uid: 'uid_fixed', platform_nickname: 'Beacon', status: 'ready',
  label: 'Studio', state_revision: 2, last_verified_at: now, created_at: now, updated_at: now,
}
const project = { id: 'p', title: 'Movies', type: 'screen_dub', status: 'active', description: '',
  default_settings: { voice: 'voice', locale: 'zh-CN' } } as ProjectDTO
const job = { id: 'film', title: 'Night crossing', media_revision: 1, project_id: 'p', media_url: '/api/media/v1',
  operation: 'new_film', status: 'done', created_at: now, state_revision: 1 } as JobPublicDTO
const item: PublishJobPublicDTO = {
  id: 'pub_1', platform: 'douyin', project_id: 'p', source_job_id: job.id, source_media_revision: 1,
  account_id: account.id, account_label: account.label, mode: 'draft', schedule_at: null, framing: 'original',
  title: 'First attempt', description: '', hashtags: [], status: 'uploading', progress: 55,
  stage_code: 'DOUYIN_UPLOADING_VIDEO', stage_text: 'raw stage text', has_diagnostic_screenshot: false,
  screenshot_url: null, remote_item_id: null, error_code: null, error: null, reconciled_at: null,
  reconcile_note: null, reconcile_outcome: null, state_revision: 4, created_at: now, updated_at: now,
}
const copy = { title: 'AI title', description: 'AI description', hashtags: ['灯塔', 'AI电影'], writer_used: 'gemini' }
const accepted = { ok: true, job_ids: [item.id], publish_job_id: item.id, publish_job: item }
const settings = {
  gemini: { model: 'writer', keys_masked: [], proxies_masked: [] },
  video: { api_base: '', model: 'video', cooldown_sec: 60 }, llm: { model: 'fallback' }, tts: {},
}
const snapshot: SnapshotPayload = {
  projects: [project], jobs: [job], assets: [], server_time: now,
  provider_status: {} as SnapshotPayload['provider_status'],
  publish_capabilities: caps, publish_accounts: [account], publish_jobs: [],
}

const response = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status })
const fetchMock = vi.fn<typeof fetch>()
const button = (name: string | RegExp) => screen.getByRole('button', { name })
const click = (name: string | RegExp) => fireEvent.click(button(name))
const change = (label: RegExp, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const body = (index: number) => JSON.parse(String(fetchMock.mock.calls[index][1]?.body))
const store = useStudioStore.getState
let stream: EventTarget
let unsubscribe: () => void
function emit<K extends keyof EventMap>(type: K, payload: EventMap[K]) {
  act(() => { stream.dispatchEvent(new MessageEvent(type, { data: JSON.stringify(payload) })) })
}
function publish(patch: Partial<PublishJobPublicDTO> = {}) {
  emit('publish.updated', { publish_job: { ...item, ...patch } })
}

beforeEach(() => {
  vi.stubGlobal('fetch', fetchMock.mockReset())
  vi.stubGlobal('EventSource', class extends EventTarget {
    constructor() { super(); stream = this }
    close() {}
  })
  store().reset()
  sessionStorage.clear()
  unsubscribe = subscribe()
  emit('snapshot', snapshot)
})
afterEach(() => {
  unsubscribe()
  vi.useRealTimers()
})

describe('Settings and Douyin accounts', () => {
  it.each([false, true])('makes only the settings request and preserves unsaved fields (enabled=%s)', async enabled => {
    emit('snapshot', { ...snapshot, publish_capabilities: enabled ? caps : disabled })
    fetchMock.mockResolvedValueOnce(response(settings))
    render(<QueryClientProvider client={new QueryClient()}>
      <SettingsModal onClose={vi.fn()}/>
    </QueryClientProvider>)
    const model = await screen.findByDisplayValue('writer')
    const key = screen.getByLabelText('视频密钥')
    fireEvent.change(model, { target: { value: 'custom' } })
    fireEvent.change(key, { target: { value: 'unsaved' } })
    if (enabled) {
      click('发布渠道 · 抖音')
      expect(model).not.toBeVisible()
      expect(model).toBeInTheDocument()
      expect(button('扫码绑定').closest('form')).toBeNull()
      click('模型与连接')
      expect(model).toBeVisible()
      expect(model).toHaveValue('custom')
      expect(key).toHaveValue('unsaved')
    } else expect(screen.queryByText('发布渠道 · 抖音')).toBeNull()
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(fetchMock).toHaveBeenCalledWith('/api/settings', expect.objectContaining({ method: 'GET' }))
  })

  const session: DouyinLoginSessionDTO = {
    id: 'dls_1', account_id: null, label: 'Night', status: 'starting', qr_url: null, qr_updated_at: null,
    expires_at: '2026-12-27T13:13:00Z', error: null, error_code: null,
  }
  const path = '/api/publish/douyin/login-sessions'
  const qr = { ...session, status: 'qr_ready', qr_url: path + '/dls_1/qr', qr_updated_at: now }
  const advance = (ms: number) => act(async () => { await vi.advanceTimersByTimeAsync(ms) })

  it('polls at 1500 ms, shows QR, countdown and scan, and stops on success', async () => {
    vi.useFakeTimers().setSystemTime(new Date(now))
    fetchMock.mockResolvedValueOnce(response(session, 201)).mockResolvedValueOnce(response(qr))
      .mockResolvedValueOnce(response({ ...qr, status: 'scanned' }))
      .mockResolvedValueOnce(response({ ...session, status: 'succeeded', account_id: account.id }))
    render(<DouyinAccountPanel/>)
    expect(fetchMock).not.toHaveBeenCalled()
    change(/账号备注/, ' Night ')
    await act(async () => { click('扫码绑定') })
    expect(body(0)).toEqual({ label: 'Night' })
    expect(fetchMock).toHaveBeenCalledWith(path, expect.objectContaining({ method: 'POST', credentials: 'same-origin' }))
    expect(screen.getByText('180 s')).toBeVisible()
    await advance(1499)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    await advance(1)
    expect(fetchMock.mock.calls[1][0]).toBe(path + '/dls_1')
    expect(screen.getByAltText('抖音登录二维码')).toHaveAttribute('src', qr.qr_url + '?v=' + encodeURIComponent(now))
    await advance(1500)
    expect(screen.getByText(/已扫码/)).toBeVisible()
    await advance(1500)
    expect(screen.queryByRole('img')).toBeNull()
    expect(button('扫码绑定')).toBeEnabled()
    await advance(5000)
    expect(fetchMock).toHaveBeenCalledTimes(4)
  })

  it('pins reauthentication to the account and discards a late poll after cancel', async () => {
    vi.useFakeTimers()
    let finish!: (value: Response) => void
    fetchMock.mockResolvedValueOnce(response(qr, 201)).mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
      .mockResolvedValueOnce(response({ ...session, status: 'cancelled' }))
    render(<DouyinAccountPanel/>)
    await act(async () => { click('重新扫码') })
    expect(body(0)).toEqual({ account_id: account.id })
    await advance(1500)
    await act(async () => { click('取消登录') })
    expect(fetchMock.mock.calls[2][0]).toBe(path + '/dls_1/cancel')
    await act(async () => { finish(response(qr)) })
    await advance(3000)
    expect(fetchMock).toHaveBeenCalledTimes(3)
    expect(screen.queryByRole('img')).toBeNull()
  })

  it('verifies, ignores equal and older SSE revisions, then unlinks without removing history', async () => {
    const verified = { ...account, status: 'needs_verification', state_revision: 3 } as const
    fetchMock.mockResolvedValueOnce(response(verified)).mockResolvedValueOnce(response({ ok: true, deleted_id: account.id }))
    publish()
    render(<DouyinAccountPanel/>)
    expect(screen.getByText(/Beacon · UID uid_fixed/)).toBeVisible()
    await act(async () => { click('校验登录') })
    expect(fetchMock).toHaveBeenCalledWith('/api/publish/accounts/acc_1/verify', expect.objectContaining({ method: 'POST' }))
    emit('publish_account.updated', { account: verified })
    emit('publish_account.updated', { account: { ...account, state_revision: 3 } })
    emit('publish_account.updated', { account })
    expect(screen.getByText('需手动验证')).toBeVisible()
    click('解绑')
    await act(async () => { click('确认解绑') })
    expect(fetchMock).toHaveBeenCalledWith('/api/publish/accounts/acc_1', expect.objectContaining({ method: 'DELETE' }))
    emit('publish_account.deleted', { account_id: account.id })
    emit('publish_account.updated', { account: verified })
    expect(screen.queryByText('Studio')).toBeNull()
    expect(store().publishJobs[item.id]).toEqual(item)
  })

  it('imports browser session cookies, clears raw textarea on success, and gives login-specific guidance on 2046 verification', async () => {
    fetchMock
      .mockResolvedValueOnce(response(account))
      .mockResolvedValueOnce(response({ ...session, status: 'failed', error_code: 'DOUYIN_VERIFICATION_REQUIRED' }, 201))
    render(<DouyinAccountPanel/>)
    change(/账号备注/, ' LocalCookie ')
    click('导入登录态')
    change(/抖音 Cookie/, ' sessionid=abc; ttwid=xyz ')
    await act(async () => { click('校验并绑定') })
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/publish/douyin/import-session',
      expect.objectContaining({ method: 'POST', credentials: 'same-origin' }),
    )
    expect(body(0)).toEqual({ label: 'LocalCookie', raw_session: 'sessionid=abc; ttwid=xyz' })
    expect(screen.queryByLabelText(/抖音 Cookie/)).toBeNull()

    // Login-session DOUYIN_VERIFICATION_REQUIRED must guide user to Import session (NOT misleading "check screenshot")
    await act(async () => { click('扫码绑定') })
    expect(screen.getByRole('alert')).toHaveTextContent(/请改用「导入登录态」/)
    expect(screen.queryByText(/请查看截图/)).toBeNull()
  })

  it('clears raw cookie textarea even when import fails, and tombstones publish history after job deletion', async () => {
    fetchMock.mockResolvedValueOnce(
      response({ ok: false, code: 'INVALID_SESSION_DATA', error: 'Invalid session', details: {} }, 422),
    )
    render(<DouyinAccountPanel/>)
    click('导入登录态')
    const box = screen.getByLabelText(/抖音 Cookie/)
    fireEvent.change(box, { target: { value: 'sessionid=secret_that_must_clear' } })
    await act(async () => { click('校验并绑定') })
    expect(screen.getByRole('alert')).toHaveTextContent(/格式无效/)
    expect(box).toHaveValue('')

    // Delayed publish.updated after job.deleted MUST NOT resurrect deleted history
    publish({ state_revision: 5 })
    expect(store().publishJobs[item.id]).toBeDefined()
    emit('job.deleted', { job_id: job.id, project_id: project.id })
    expect(store().publishJobs[item.id]).toBeUndefined()
    publish({ state_revision: 6 })
    expect(store().publishJobs[item.id]).toBeUndefined()
  })
})

describe('Release selection', () => {
  it.each(['cinema', 'screen_dub'])('gates %s and uses the displayed revision even after an update', async operation => {
    const source: JobPublicDTO = operation === 'cinema' ? job : { ...job, operation: 'screen_dub', status: 'awaiting_review' }
    emit('snapshot', { ...snapshot, jobs: [source], publish_capabilities: disabled })
    function page(archived: boolean, movie = source) {
      return operation === 'cinema' ?
        <Releases jobs={[movie]} archived={archived} onSelect={vi.fn()} onSequel={vi.fn()}/> :
        <MemoryRouter><DubbingProjectPage project={{ ...project, status: archived ? 'archived' : 'active' }}/></MemoryRouter>
    }
    const view = render(page(false))
    if (operation === 'screen_dub') click(/成品与再编辑/)
    expect(screen.queryByText('发抖音')).toBeNull()
    view.rerender(page(true))
    act(() => useStudioStore.setState({ publishCapabilities: caps }))
    expect(screen.queryByText('发抖音')).toBeNull()
    view.rerender(page(false))
    const newer = { ...source, media_url: '/api/media/v2', media_revision: 2, state_revision: 2 }
    emit('job.updated', { job: newer })
    view.rerender(page(false, newer))
    expect(button(/切换到新版/)).toBeVisible()
    expect(fetchMock).not.toHaveBeenCalled()
    fetchMock.mockResolvedValueOnce(response(copy)).mockResolvedValueOnce(response(accepted, 202))
    click('发抖音')
    click('AI 生成抖音文案')
    await screen.findByDisplayValue(copy.title)
    expect(fetchMock.mock.calls[0][0]).toBe('/api/jobs/film/publish/douyin/draft-copy')
    expect(body(0)).toEqual({ media_revision: 1 })
    click('确认存入草稿箱')
    await screen.findByText('发布请求已受理')
    expect(fetchMock.mock.calls[1][0]).toBe('/api/jobs/film/publish/douyin')
    expect(body(1)).toMatchObject({ media_revision: 1, mode: 'draft', schedule_at: null, framing: 'original' })
  })
})

describe('Douyin publish workflow', () => {
  const modal = <DouyinPublishModal job={job} onClose={vi.fn()}/>

  it('preserves edits made during generation until the operator explicitly applies the suggestion', async () => {
    let finish!: (response: Response) => void
    fetchMock.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    render(modal)
    click('AI 生成抖音文案')
    change(/^标题/, 'My title')
    change(/^描述/, 'My description')
    change(/^#话题/, '#One #one Two')
    await act(async () => { finish(response(copy)) })
    expect(screen.getByDisplayValue('My title')).toBeVisible()
    expect(screen.getByDisplayValue('My description')).toBeVisible()
    expect(button('移除 #One')).toBeVisible()
    expect(screen.queryByText('#one')).toBeNull()
    click('覆盖当前文案')
    expect(screen.getByDisplayValue(copy.title)).toBeVisible()
    expect(screen.getByDisplayValue(copy.description)).toBeVisible()
    click('移除 #灯塔')
    expect(screen.queryByText('#灯塔')).toBeNull()
  })

  it('checks ready accounts, code point counts and hashtag limits before immediate publication', async () => {
    emit('publish_account.updated', { account: { ...account, status: 'expired', state_revision: 3 } })
    render(modal)
    expect(button('确认存入草稿箱')).toBeDisabled()
    click('绑定 / 重新扫码')
    expect(button('重新扫码')).toBeVisible()
    click('绑定 / 重新扫码')
    emit('publish_account.updated', { account: { ...account, state_revision: 4 } })
    change(/发布账号/, account.id)
    click('立即发布')
    const submit = button('确认立即发布')
    change(/^标题/, '🌊'.repeat(31))
    expect(submit).toBeDisabled()
    change(/^标题/, '🌊'.repeat(30))
    change(/^描述/, '字'.repeat(301))
    expect(submit).toBeDisabled()
    change(/^描述/, '字'.repeat(300))
    change(/^#话题/, 'a b c d e f')
    expect(submit).toBeDisabled()
    change(/^#话题/, 'a'.repeat(21))
    expect(submit).toBeDisabled()
    change(/^#话题/, '#Sea sea 夜')
    fetchMock.mockResolvedValueOnce(response(accepted, 202))
    fireEvent.click(submit)
    await screen.findByText('发布请求已受理')
    expect(body(0)).toMatchObject({ mode: 'immediate', schedule_at: null, hashtags: ['Sea', '夜'] })
  })

  it('previews Beijing time, submits a whole UTC minute, and retries the same admission after a lost response', async () => {
    const local = new Date(Date.now() + 86400000)
    local.setSeconds(0, 0)
    const localInput = new Date(local.getTime() - local.getTimezoneOffset() * 60000).toISOString().slice(0, 16)
    const preview = new Date(local.getTime() + 8 * 3600000).toISOString().slice(0, 16).replace('T', ' ')
    fetchMock.mockRejectedValueOnce(new TypeError('offline')).mockResolvedValueOnce(response(accepted, 202))
    render(modal)
    click(/9:16 电影黑边/)
    expect(screen.getByText(/原成片不会被修改/)).toBeVisible()
    click('定时发布')
    expect(button('确认定时发布')).toBeDisabled()
    change(/定时时间/, localInput + ':30')
    expect(button('确认定时发布')).toBeDisabled()
    change(/定时时间/, localInput)
    expect(screen.getByText(/北京时间 \(UTC\+8\)/)).toHaveTextContent(preview)
    click('确认定时发布')
    await screen.findByRole('alert')
    expect(body(0)).toEqual({
      request_id: expect.stringMatching(/^[a-f\d]{8}-[a-f\d]{4}-4[a-f\d]{3}-[89ab][a-f\d]{3}-[a-f\d]{12}$/),
      mode: 'scheduled', schedule_at: local.toISOString().replace('.000Z', 'Z'), framing: 'letterbox_9_16',
      media_revision: 1, account_id: account.id, title: job.title, description: '', hashtags: [],
    })
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ credentials: 'same-origin', headers: { 'Content-Type': 'application/json' } })
    expect(sessionStorage.getItem(sessionStorage.key(0)!)).toBe(body(0).request_id)
    click('确认定时发布')
    await screen.findByText('发布请求已受理')
    expect(body(1)).toEqual(body(0))
    expect(sessionStorage.length).toBe(0)
  })

  it('checks the fresh schedule window but replays an uncertain request after reload inside 125 minutes', async () => {
    vi.useFakeTimers({ toFake: ['Date'] }).setSystemTime(new Date(now))
    const payload = { title: 'Replay', description: '', hashtags: [], media_revision: 1, mode: 'scheduled' as const,
      account_id: account.id, schedule_at: '2026-12-27T15:15:00Z', framing: 'original' as const }
    for (const schedule_at of ['2026-12-27T15:14:00Z', '2027-01-10T13:11:00Z']) {
      await expect(api.publishDouyin(job.id, { ...payload, schedule_at })).rejects.toMatchObject({
        body: { code: 'INVALID_SCHEDULE_TIME' },
      })
    }
    expect(fetchMock).not.toHaveBeenCalled()
    expect(sessionStorage.length).toBe(0)
    fetchMock.mockRejectedValueOnce(new TypeError('lost')).mockResolvedValueOnce(response(accepted, 202))
    await expect(api.publishDouyin(job.id, payload)).rejects.toThrow('lost')
    vi.setSystemTime(new Date('2026-12-27T13:11:00Z'))
    vi.resetModules()
    const reloaded = (await import('../api/client')).api
    await Promise.all([reloaded.publishDouyin(job.id, payload), reloaded.publishDouyin(job.id, payload)])
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(body(0)).toEqual(body(1))
    expect(sessionStorage.length).toBe(0)
  })

  it('filters history, merges revisions, shows diagnostics for arbitrary errors and gates cancellation', async () => {
    emit('snapshot', { ...snapshot, publish_jobs: [item, { ...item, id: 'other', title: 'Other film', source_job_id: 'other' }] })
    render(modal)
    expect(screen.queryByText(/Other film/)).toBeNull()
    expect(screen.getByRole('progressbar')).toHaveAttribute('value', '55')
    expect(screen.getByText(zh.publishStage.DOUYIN_UPLOADING_VIDEO)).toBeVisible()
    publish({ state_revision: 3, progress: 30 })
    publish({ state_revision: 4, progress: 40 })
    expect(screen.getByText('55%')).toBeVisible()
    fetchMock.mockResolvedValueOnce(response({ ...item, status: 'cancelled' }))
    await act(async () => { click('取消发布') })
    expect(fetchMock).toHaveBeenCalledWith('/api/publish/jobs/pub_1/cancel', expect.objectContaining({ method: 'POST' }))
    publish({ status: 'submitting', stage_code: 'DOUYIN_SUBMITTING', state_revision: 5 })
    expect(screen.queryByText('取消发布')).toBeNull()
    publish({ status: 'failed', stage_code: 'FAILED', state_revision: 6, error_code: 'DOUYIN_SELECTOR_CHANGED',
      has_diagnostic_screenshot: true, screenshot_url: '/api/publish/jobs/pub_1/screenshot' })
    expect(screen.getByText(zh.error.DOUYIN_SELECTOR_CHANGED)).toBeVisible()
    expect(screen.getByAltText('诊断截图')).toHaveAttribute('src', '/api/publish/jobs/pub_1/screenshot?v=6')
    emit('job.deleted', { job_id: job.id, project_id: 'p' })
    expect(Object.keys(store().publishJobs)).toEqual(['other'])
    emit('project.deleted', { project_id: 'p' })
    expect(store().publishJobs).toEqual({})
  })

  it.each(['queued', 'preparing'] as const)('allows cancellation while %s and disables duplicate submission', status => {
    publish({ status })
    render(modal)
    expect(button('取消发布')).toBeEnabled()
    expect(button('确认存入草稿箱')).toBeDisabled()
  })

  it.each([
    ['已确认发布成功', 'confirmed_published'],
    ['确认未发布，解锁重发', 'confirmed_not_published'],
  ])('sends the explicit reconciliation outcome for %s', async (label, resolution) => {
    publish({ status: 'needs_reconciliation', stage_code: 'NEEDS_RECONCILIATION', error_code: 'NEEDS_RECONCILIATION' })
    render(modal)
    const row = within(screen.getByRole('article'))
    expect(row.queryByText('取消发布')).toBeNull()
    fetchMock.mockResolvedValueOnce(response(resolution === 'confirmed_not_published'
      ? { ok: false, code: 'PUBLISH_WORKER_STILL_ACTIVE' } : { ...item, status: 'done' },
      resolution === 'confirmed_not_published' ? 409 : 200))
    click(label)
    await waitFor(() => expect(button(label)).toBeEnabled())
    expect(fetchMock).toHaveBeenCalledWith('/api/publish/jobs/pub_1/reconcile', expect.objectContaining({ method: 'POST' }))
    expect(body(0)).toEqual({ resolution })
    if (resolution === 'confirmed_not_published') expect(row.getByRole('alert')).toHaveTextContent(zh.error.PUBLISH_WORKER_STILL_ACTIVE)
  })

  it('clears sensitive data on an older snapshot and covers both catalogs', () => {
    publish()
    emit('snapshot', { jobs: [], projects: [], assets: [], provider_status: snapshot.provider_status, server_time: now })
    expect(store()).toMatchObject({ publishCapabilities: null, publishJobs: {}, publishAccounts: {} })
    for (const catalog of [zh, en]) {
      expect(Object.keys(catalog.publishStage)).toHaveLength(11)
      expect(Object.keys(catalog.publishStatus)).toHaveLength(8)
      expect(catalog.error.DOUYIN_AUTH_REQUIRED).toContain('VF_ACCESS_TOKEN')
    }
  })
})
