import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import { api, CHUNK_SIZE } from '../api/client'
import type { DubPlan, JobPublicDTO, ProjectDTO } from '../api/types'
import { useStudioStore } from '../api/sse'
import { LocaleProvider, useI18n } from '../i18n'
import { DubbingProjectPage } from '../features/dubbing/DubbingProjectPage'
import { isPlanValid } from '../features/dubbing/ReviewWorkbench'
import { JobDrawer } from '../features/jobs/JobDrawer'
import { ResumeButton } from '../features/jobs/JobMonitor'

const meta = { context: 'Desktop', voice: 'en-US-AriaNeural', locale: 'en-US' as const, show_hud: false }
const plan: DubPlan = {
  ...meta, source_asset_id: 'ast_source', source_url: '/api/media/ast_source',
  source_width: 1280, source_height: 720, source_fps: 24, source_duration_sec: 10,
  steps: [], cuts: [], privacy_items: [],
}
const project: ProjectDTO = {
  id: 'prj_dub', status: 'active', type: 'screen_dub', title: 'Tutorial', description: '',
  cover_url: null, cover_asset_id: null, created_at: '', updated_at: '',
  counts: { total_jobs: 1, done_jobs: 0, running_jobs: 0, failed_jobs: 0 },
  default_settings: { locale: meta.locale, voice: meta.voice, director_preset: 'auto', aspect_ratio: '16:9', style_bible: '', protagonist: '' },
}

const job: JobPublicDTO = {
  id: 'job_dub', project_id: project.id, title: 'Demo', operation: 'screen_dub', cinema_mode: null, storyboard_id: null,
  status: 'awaiting_review', active_node: 'review', progress: 50, stage_code: 'AWAITING_REVIEW',
  stage_params: { privacy_count: 0, step_count: 0 }, stage_text: '', steps: [], shot_items: [], dub_plan: plan,
  can_extend: false, can_resume: false, resume_mode: null, has_cloud_checkpoint: false, state_revision: 7,
  media_revision: 0, media_url: null, preview_url: null, parent_job_id: null, parent_title: null,
  parent_revision: null, base_duration: null, extension_duration: null, target_duration: null, actual_duration: null,
  error_code: null, error: null, failed_stage: null, failed_reel: null, created_at: '', updated_at: '',
}

function English() {
  const { setLocale } = useI18n()
  return <button onClick={() => setLocale('en-US')}>English</button>
}

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  useStudioStore.setState({ jobs: {}, projects: {} })
  localStorage.clear()
})

it('sends ordered, exact 3 MiB multipart chunks with immutable IDs and first-only settings', async () => {
  const forms: FormData[] = []
  const size = 3145728
  const file = new File([new Uint8Array(size * 2 + 9)], 'capture.mp4')
  vi.stubGlobal('fetch', vi.fn(async (path: string, init: RequestInit) => {
    expect(path).toBe('/api/projects/prj_dub/dubbing/upload-chunk')
    expect(init.method).toBe('POST')
    const form = init.body as FormData
    forms.push(form)
    return forms.length < 3
      ? Response.json({ ok: true, received_chunks: forms.length, total_chunks: 3, received_bytes: forms.length * size, complete: false, upload_id: form.get('upload_id') })
      : Response.json({ ok: true, job_ids: [job.id] }, { status: 202 })
  }))
  const progress = vi.fn()
  const result = await api.upload(project.id, file, meta, progress)
  expect(result.job_ids).toEqual([job.id])
  expect(forms.map(f => (f.get('chunk') as Blob).size)).toEqual([size, size, 9])
  for (const field of ['upload_id', 'request_id']) {
    expect(new Set(forms.map(f => f.get(field))).size).toBe(1)
    expect(forms[0].get(field)).toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/)
  }
  forms.forEach((f, index) => {
    expect(f.get('chunk_index')).toBe(String(index))
    expect(f.get('filename')).toBe(file.name)
    expect(f.get('total_chunks')).toBe('3')
    expect(f.get('total_size')).toBe(String(file.size))
    for (const [key, value] of Object.entries(meta)) expect(f.get(key)).toBe(index === 0 ? String(value) : null)
  })
  expect(progress).toHaveBeenLastCalledWith(1)
})

it('joins concurrent uploads, retries the lost final chunk and retires both IDs on acceptance', async () => {
  const file = new File(['clip'], 'capture.mp4')
  const fetcher = vi.fn<typeof fetch>(async () => Response.json({ok:true,job_ids:[job.id]}, {status:202}))
    .mockRejectedValueOnce(new TypeError('connection lost'))
  vi.stubGlobal('fetch', fetcher)
  const upload = () => api.upload(project.id, file, meta)
  await expect(upload()).rejects.toThrow('connection lost')
  await Promise.all([upload(), upload()])
  await upload()
  expect(fetcher).toHaveBeenCalledTimes(3)
  for (const field of ['upload_id', 'request_id']) {
    const ids = fetcher.mock.calls.map(([,init]) => (init?.body as FormData).get(field))
    expect(ids[1]).toBe(ids[0])
    expect(ids[2]).not.toBe(ids[1])
  }
})

it.each([null, '', {}, '  '])('keeps both upload IDs after a malformed final job ID %j and 401', async invalid => {
  const file = new File(['clip'], 'capture.mp4')
  const fetcher = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(Response.json({ ok: true, job_ids: [invalid] }, { status: 202 }))
    .mockResolvedValueOnce(Response.json({ ok: false, code: 'AUTH_REQUIRED', error: 'Login' }, { status: 401 }))
    .mockResolvedValueOnce(Response.json({ ok: true, job_ids: [job.id] }, { status: 202 }))
  vi.stubGlobal('fetch', fetcher)
  const upload = () => api.upload(project.id, file, meta)
  await expect(upload()).rejects.toThrow('Invalid admission response')
  await expect(upload()).rejects.toMatchObject({ status: 401 })
  await expect(upload()).resolves.toEqual({ ok: true, job_ids: [job.id] })
  for (const field of ['request_id', 'upload_id']) {
    const ids = fetcher.mock.calls.map(([, init]) => (init?.body as FormData).get(field))
    expect(ids[0]).toEqual(expect.any(String))
    expect(ids).toEqual([ids[0], ids[0], ids[0]])
  }
})

it('retries only the final chunk with both original IDs when the 202 body read fails', async () => {
  const file = new File([new Uint8Array(CHUNK_SIZE + 1)], 'capture.mp4')
  const broken = Response.json({ ok: true, job_ids: [job.id] }, { status: 202 })
  vi.spyOn(broken, 'json').mockRejectedValueOnce(new TypeError('stream interrupted'))
  const forms: FormData[] = []
  vi.stubGlobal('fetch', vi.fn<typeof fetch>(async (_, init) => {
    const form = init?.body as FormData
    forms.push(form)
    if (form.get('chunk_index') === '0') return Response.json({ ok: true, received_bytes: CHUNK_SIZE })
    if (forms.length === 2) return broken
    return Response.json({ ok: true, job_ids: [job.id] }, { status: 202 })
  }))
  const upload = () => api.upload(project.id, file, meta)
  await expect(upload()).rejects.toThrow('stream interrupted')
  await expect(upload()).resolves.toEqual({ ok: true, job_ids: [job.id] })
  await upload()
  expect(forms.map(form => form.get('chunk_index'))).toEqual(['0', '1', '1', '0', '1'])
  for (const field of ['upload_id', 'request_id']) {
    expect(forms[2].get(field)).toBe(forms[1].get(field))
    expect(forms[3].get(field)).not.toBe(forms[2].get(field))
  }
})

it('localizes the live drawer and uploader in place without REST reads', () => {
  const fetcher = vi.fn()
  vi.stubGlobal('fetch', fetcher)
  useStudioStore.setState({ jobs: { [job.id]: job }, projects: { [project.id]: project } })
  render(<MemoryRouter><LocaleProvider><English /><DubbingProjectPage project={project} /><JobDrawer /></LocaleProvider></MemoryRouter>)
  fireEvent.click(screen.getByRole('button', { name: /任务队列/ }))
  expect(screen.getByText(/拖入录屏/)).toBeTruthy()
  fireEvent.click(screen.getByText('English'))
  expect(screen.getByText(/Drop a recording/)).toBeTruthy()
  expect(screen.getByRole('button', { name: /Job queue/ })).toBeTruthy()
  expect(fetcher).not.toHaveBeenCalled()
})

it('draws backwards into clamped frame coordinates and saves only editable fields with the visible revision', async () => {
  // jsdom 26 falls back to Event, which discards coordinates and pointer IDs.
  if (!window.PointerEvent) vi.stubGlobal('PointerEvent', class extends MouseEvent {
    readonly pointerId: number
    constructor(type: string, init: PointerEventInit) {
      super(type, init)
      this.pointerId = init.pointerId ?? 0
    }
  })
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  useStudioStore.setState({ jobs: { [job.id]: job } })
  const fetcher = vi.fn(async () => Response.json({ ...job, state_revision: 8 }))
  vi.stubGlobal('fetch', fetcher)
  render(<MemoryRouter><LocaleProvider><English /><DubbingProjectPage project={project} /></LocaleProvider></MemoryRouter>)
  fireEvent.click(screen.getByText('English'))
  fireEvent.click(screen.getAllByText('Privacy & narration')[0])
  const canvas = screen.getByLabelText('Draw privacy boxes')
  vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue(new DOMRect(40, 30, 320, 180))
  fireEvent.pointerMove(canvas, { clientX: 60, clientY: 50, pointerId: 1 })
  fireEvent.pointerDown(canvas, { clientX: 280, clientY: 120, pointerId: 1 })
  fireEvent.pointerUp(canvas, { clientX: 60, clientY: 50, pointerId: 2 })
  fireEvent.pointerMove(canvas, { clientX: 10, clientY: 210, pointerId: 1 })
  fireEvent.pointerUp(canvas, { clientX: 10, clientY: 270, pointerId: 1 })
  fireEvent.click(screen.getByRole('button', { name: 'Save review' }))
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1))
  const [url, init] = (fetcher.mock.calls as unknown as [string, RequestInit][])[0]
  expect(url).toBe('/api/jobs/job_dub/dub-review')
  expect(init.method).toBe('PUT')
  expect(JSON.parse(String(init.body))).toEqual({
    ...meta, expected_state_revision: 7, steps: [], cuts: [],
    privacy_items: [expect.objectContaining({ x: 0, y: 0.5, width: 0.75, height: 0.5, action: 'mosaic' })],
  })
})

const quarantined: JobPublicDTO = {
  ...job, status: 'failed', error_code: 'PRIVACY_SCAN_FAILED', dub_plan: null,
  can_resume: true, resume_mode: 'reanalyze', state_revision: 8,
}

function editReview() {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  useStudioStore.setState({ jobs: { [job.id]: job } })
  render(<MemoryRouter><LocaleProvider><English /><DubbingProjectPage project={project} /></LocaleProvider></MemoryRouter>)
  fireEvent.click(screen.getByText('English'))
  fireEvent.click(screen.getAllByText('Privacy & narration')[0])
  fireEvent.change(screen.getByLabelText('Recording context'), { target: { value: 'Edited context' } })
  expect(screen.getByText(/Unsaved/)).toBeTruthy()
  expect(window.dispatchEvent(new Event('beforeunload', { cancelable: true }))).toBe(false)
}

function privacyFailure() {
  return Response.json({
    ok: false, code: 'PRIVACY_SCAN_FAILED', error: 'Privacy scan failed', details: {},
  }, { status: 409 })
}

it('refreshes a quarantined review without SSE and opens the monitor without prompting', async () => {
  const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false)
  const fetcher = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(privacyFailure())
    .mockResolvedValueOnce(Response.json(quarantined))
  vi.stubGlobal('fetch', fetcher)
  editReview()
  fireEvent.click(screen.getByRole('button', { name: 'Save review' }))

  expect(fetcher).toHaveBeenNthCalledWith(1, '/api/jobs/job_dub/dub-review', expect.objectContaining({ method: 'PUT' }))
  await waitFor(() => expect(fetcher).toHaveBeenNthCalledWith(2, '/api/jobs/job_dub', expect.objectContaining({ method: 'GET' })))
  const recover = await screen.findByRole('button', { name: 'Open monitor to reanalyze' })
  expect(window.dispatchEvent(new Event('beforeunload', { cancelable: true }))).toBe(true)
  fireEvent.click(recover)
  expect(confirm).not.toHaveBeenCalled()
  expect(screen.getByRole('heading', { name: 'Render monitor' })).toBeTruthy()
})

it('clears the dirty flag even if the quarantine refresh fails', async () => {
  vi.stubGlobal('fetch', vi.fn<typeof fetch>()
    .mockResolvedValueOnce(privacyFailure())
    .mockRejectedValueOnce(new TypeError('offline')))
  editReview()
  fireEvent.click(screen.getByRole('button', { name: 'Save review' }))
  await screen.findByRole('alert')
  expect(window.dispatchEvent(new Event('beforeunload', { cancelable: true }))).toBe(true)
})

it('clears the dirty flag when SSE quarantines the edited review', () => {
  editReview()
  act(() => useStudioStore.setState({ jobs: { [job.id]: quarantined } }))
  expect(screen.getByRole('button', { name: 'Open monitor to reanalyze' })).toBeTruthy()
  expect(window.dispatchEvent(new Event('beforeunload', { cancelable: true }))).toBe(true)
})

it.each([8, 9])('compares the quarantine refresh with revision %i received during the GET', async revision => {
  const updated = { ...job, state_revision: revision }
  const fetcher = vi.fn<typeof fetch>()
    .mockResolvedValueOnce(privacyFailure())
    .mockImplementationOnce(async () => {
      useStudioStore.setState({ jobs: { [job.id]: updated } })
      return Response.json(quarantined)
    })
  vi.stubGlobal('fetch', fetcher)
  editReview()
  fireEvent.click(screen.getByRole('button', { name: 'Save review' }))
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2))
  await waitFor(() => expect(screen.queryByText(/Working\. Keep this page open/)).toBeNull())
  expect(useStudioStore.getState().jobs[job.id]).toEqual(revision === 8 ? quarantined : updated)
})

it('checks cut union with privacy cuts, invalid bounds and source duration', () => {
  const mask = { id: 'a', action: 'cut' as const, start_sec: 1, end_sec: 10, label: 'a', x: 0, y: 0, width: 1, height: 1 }
  expect(isPlanValid({ ...plan, privacy_items: [mask] })).toBe(true)
  expect(isPlanValid({ ...plan, privacy_items: [mask], cuts: [{ start_sec: 0, end_sec: 2 }] })).toBe(false)
  expect(isPlanValid({ ...plan, privacy_items: [{ ...mask, x: 0.1 }] })).toBe(false)
  expect(isPlanValid({ ...plan, cuts: [{ start_sec: 0, end_sec: 11 }] })).toBe(false)
})

it('hides unauthorized recovery and binds confirmation to displayed mode and revision', async () => {
  const fetcher = vi.fn(async () => Response.json({ ok: true, job_ids: [job.id] }, { status: 202 }))
  vi.stubGlobal('fetch', fetcher)
  const failed = { ...job, status: 'failed' as const, can_resume: true, resume_mode: 'rerender_dub' as const }
  const view = (value: JobPublicDTO) => <LocaleProvider><English /><ResumeButton job={value} /></LocaleProvider>
  const { rerender } = render(view({ ...failed, can_resume: false }))
  fireEvent.click(screen.getByText('English'))
  expect(screen.queryByRole('button', { name: /Resume/ })).toBeNull()
  rerender(view(failed))
  fireEvent.click(screen.getByRole('button', { name: /Resume/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Confirm recovery' }))
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1))
  const [url, init] = (fetcher.mock.calls as unknown as [string, RequestInit][])[0]
  expect(url).toBe('/api/jobs/job_dub/resume')
  expect(JSON.parse(String(init.body))).toEqual({ expected_state_revision: 7, expected_resume_mode: 'rerender_dub', request_id: expect.any(String) })
})

it('removes only the clicked mask by index even if two items ever share an id (P1-R7-04)', () => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  const collidingPlan: DubPlan = {
    ...plan,
    privacy_items: [
      { id: 'dup64', label: 'Mask One', action: 'mosaic', start_sec: 0.5, end_sec: 2.0, x: 0.1, y: 0.1, width: 0.2, height: 0.2 },
      { id: 'dup64', label: 'Mask Two', action: 'blur', start_sec: 2.5, end_sec: 4.0, x: 0.4, y: 0.4, width: 0.2, height: 0.2 },
    ],
  }
  useStudioStore.setState({ jobs: { [job.id]: { ...job, dub_plan: collidingPlan } } })
  render(<MemoryRouter><LocaleProvider><English /><DubbingProjectPage project={project} /></LocaleProvider></MemoryRouter>)
  fireEvent.click(screen.getByText('English'))
  fireEvent.click(screen.getAllByText('Privacy & narration')[0])
  expect(screen.getByDisplayValue('Mask One')).toBeTruthy()
  expect(screen.getByDisplayValue('Mask Two')).toBeTruthy()
  const removeButtons = screen.getAllByRole('button', { name: 'Remove' })
  fireEvent.click(removeButtons[0])
  expect(screen.queryByDisplayValue('Mask One')).toBeNull()
  expect(screen.getByDisplayValue('Mask Two')).toBeTruthy()
})

