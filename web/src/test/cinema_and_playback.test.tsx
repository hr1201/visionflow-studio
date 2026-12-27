import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { JobPublicDTO, StoryboardDTO } from '../api/types'
import { LocaleProvider, useI18n } from '../i18n'
import { MediaPlayer } from '../components/MediaPlayer'
import { DirectorInspector } from '../features/cinema/DirectorInspector'
import { StoryboardEditor } from '../features/cinema/StoryboardEditor'
import { SequelModal } from '../features/cinema/SequelModal'
import { useStudioStore } from '../api/sse'

const movie = {
  id: 'job_a', media_url: '/api/media/ast_a', media_revision: 2,
  state_revision: 7, title: 'Midnight', can_extend: true,
} as JobPublicDTO

function LanguageButton() {
  const { setLocale } = useI18n()
  return <button onClick={() => setLocale('en-US')}>EN</button>
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  localStorage.clear()
})

describe('release player', () => {
  it('pins playback to the selected media until explicit user action', () => {
    const view = (job: JobPublicDTO) => <LocaleProvider>
      <LanguageButton/><MediaPlayer job={job}/>
    </LocaleProvider>
    const { container, rerender } = render(view(movie))
    const video = container.querySelector('video')!
    video.currentTime = 8
    rerender(view({ ...movie, state_revision: 8 }))
    fireEvent.click(screen.getByText('EN'))
    expect(container.querySelector('video')).toBe(video)
    expect(video.currentTime).toBe(8)
    expect(screen.queryByRole('button', { name: /switch/i })).toBeNull()
    const update = { ...movie, state_revision: 9, media_revision: 3, media_url: '/api/media/ast_b' }
    rerender(view(update))
    expect(container.querySelector('video')).toBe(video)
    expect(video.getAttribute('src')).toBe(movie.media_url)
    expect(video.currentTime).toBe(8)
    fireEvent.click(screen.getByRole('button', { name: /switch/i }))
    expect(container.querySelector('video')!.getAttribute('src')).toBe(update.media_url)
  })

  it('opens the sequel preview five seconds before the end and binds the displayed revision', async () => {
    const submit = vi.fn().mockResolvedValue(new Response(JSON.stringify({ok:true,job_ids:['job_b']}),{status:202}))
    vi.stubGlobal('fetch', submit)
    const { container } = render(<LocaleProvider>
      <SequelModal parent={movie} onClose={vi.fn()} onAccepted={vi.fn()}/>
    </LocaleProvider>)
    const video = container.querySelector('video')!
    Object.defineProperty(video, 'duration', {value: 42})
    fireEvent.loadedMetadata(video)
    expect(video.currentTime).toBe(37)
    fireEvent.change(container.querySelector('textarea')!, { target: { value: 'Fade to blue.' } })
    fireEvent.submit(container.querySelector('form')!)
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1))
    const [path, options] = submit.mock.calls[0]
    expect(path).toBe('/api/jobs/job_a/sequel')
    expect(JSON.parse(options.body)).toMatchObject({parent_revision:2,script:'Fade to blue.'})
  })
})

const layers = {
  subject: 'A fox', action: 'running', camera: 'wide', lighting: 'dawn',
  sound: 'water', environment: 'forest', dialogue: [],
}
const draft = {
  id: 'prv_a', project_id: 'prj_a', revision: 3, status: 'draft', writer_used: 'gemini',
  effective_aspect_ratio: '16:9', writer_note: null, is_fallback: false,
  settings: { locale: 'zh-CN', duration_sec: 15, cinema_mode: 'native_extend' },
  reel_plan: [
    { reel: 1, duration_sec: 5, mode: 'generate' },
    { reel: 2, duration_sec: 10, mode: 'extend' },
  ],
  blueprint: {
    title: 'Dawn', synopsis: 'Running at dawn',
    reels: [
      { ...layers, reel: 1, duration_sec: 5, dialogue: [{start_sec:0,end_sec:1,speaker:'Fox',text:'一 二 三 四'}] },
      { ...layers, reel: 2, duration_sec: 10 },
    ],
  },
} as StoryboardDTO

function edit(board = draft) {
  return render(<LocaleProvider>
    <StoryboardEditor board={board} onSaved={vi.fn()} onShoot={vi.fn()} busy={false}/>
  </LocaleProvider>)
}

describe('storyboard editing', () => {
  it('shows proportional reels and autosaves six-layer edits with the original revision', async () => {
    const patch = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ...draft, revision:4 })))
    vi.stubGlobal('fetch',patch)
    edit()
    const timeline = screen.getAllByRole('tab')
    expect(timeline.map(tab => tab.style.flexGrow)).toEqual(['5','10'])
    expect(screen.getByText(/4\.0.*3\.5/)).toBeTruthy()
    fireEvent.change(screen.getByDisplayValue('A fox'), {target:{value:'A wolf'}})
    await waitFor(() => expect(patch).toHaveBeenCalledTimes(1), {timeout:2500})
    expect(patch.mock.calls[0][0]).toBe('/api/storyboards/prv_a')
    const init = patch.mock.calls[0][1]
    expect(init.method).toBe('PATCH')
    const blueprint = structuredClone(draft.blueprint)
    blueprint.reels[0].subject = 'A wolf'
    expect(JSON.parse(init.body)).toEqual({expected_revision:3,blueprint})
  })

  it('counts Unicode code points excluding whitespace, uses the script locale and blocks invalid intervals', () => {
    const board = structuredClone(draft)
    board.settings.locale = 'en-US'
    board.blueprint.reels[0].dialogue[0].text = '🦊 abcdefghijklmnop'
    const patch = vi.fn()
    vi.stubGlobal('fetch',patch)
    edit(board)
    expect(screen.getByText(/17\.0.*16/)).toBeTruthy()
    fireEvent.change(screen.getByDisplayValue('1'),{target:{value:'6'}})
    expect(screen.getByRole('alert')).toBeTruthy()
    expect(patch).not.toHaveBeenCalled()
  })

  it('displays distinct @Image1 and @Image2 slots when both character and scene references are configured (P1-R7-07)', () => {
    useStudioStore.setState({
      assets: {
        ast_c: { id: 'ast_c', project_id: null, scope: 'global', kind: 'character_ref', role: 'character', name: 'Hero', url: '/api/media/ast_c', width: 512, height: 512, duration_sec: null, size_bytes: 100, usage_count: 1, created_at: '' },
        ast_s: { id: 'ast_s', project_id: null, scope: 'global', kind: 'scene_ref', role: 'scene', name: 'Neon Alley', url: '/api/media/ast_s', width: 512, height: 512, duration_sec: null, size_bytes: 100, usage_count: 1, created_at: '' },
      },
    })
    const { rerender } = render(<LocaleProvider>
      <LanguageButton />
      <DirectorInspector
        settings={{
          title: 'Dual', script: 'S', duration_sec: 12, aspect_ratio: '16:9', director_preset: 'auto',
          style_bible: '', protagonist: '', character_asset_id: 'ast_c', scene_asset_id: 'ast_s',
          cinema_mode: 'native_extend', locale: 'en-US',
        }}
        change={vi.fn()} pick={vi.fn()} locked={false}
      />
    </LocaleProvider>)
    fireEvent.click(screen.getByText('EN'))
    const charBtn = screen.getByRole('button', { name: /Hero/ })
    const sceneBtn = screen.getByRole('button', { name: /Neon Alley/ })
    expect(charBtn.textContent).toContain('@Image1')
    expect(sceneBtn.textContent).toContain('@Image2')
    expect(sceneBtn.textContent).not.toContain('@Image1')

    // When only scene is set, scene effectively becomes @Image1
    rerender(<LocaleProvider>
      <LanguageButton />
      <DirectorInspector
        settings={{
          title: 'SceneOnly', script: 'S', duration_sec: 12, aspect_ratio: '16:9', director_preset: 'auto',
          style_bible: '', protagonist: '', character_asset_id: null, scene_asset_id: 'ast_s',
          cinema_mode: 'native_extend', locale: 'en-US',
        }}
        change={vi.fn()} pick={vi.fn()} locked={false}
      />
    </LocaleProvider>)
    expect(screen.getByRole('button', { name: /Neon Alley/ }).textContent).toContain('@Image1')
  })

  it('disables reference slots in storyboard_i2v mode with an explicit unsupported notice (P1-R8-04)', () => {
    const pick = vi.fn()
    render(<LocaleProvider>
      <LanguageButton />
      <DirectorInspector
        settings={{
          title: 'Classic', script: 'S', duration_sec: 12, aspect_ratio: '16:9', director_preset: 'auto',
          style_bible: '', protagonist: '', character_asset_id: null, scene_asset_id: null,
          cinema_mode: 'storyboard_i2v', locale: 'en-US',
        }}
        change={vi.fn()} pick={pick} locked={false}
      />
    </LocaleProvider>)
    fireEvent.click(screen.getByText('EN'))
    expect(screen.getByText(/does not use reference/i)).toBeTruthy()
    const charBtn = screen.getByRole('button', { name: /Character/i }) as HTMLButtonElement
    const sceneBtn = screen.getByRole('button', { name: /Scene/i }) as HTMLButtonElement
    expect(charBtn.disabled).toBe(true)
    expect(sceneBtn.disabled).toBe(true)
    fireEvent.click(charBtn)
    expect(pick).not.toHaveBeenCalled()
  })

  it('renders a recoverable invalid-storyboard state without crashing on malformed persisted storyboard payloads (P1-R11-01)', () => {
    const cases: StoryboardDTO[] = [
      { ...draft, blueprint: {} as unknown as StoryboardDTO['blueprint'] },
      { ...draft, reel_plan: [null] as unknown as StoryboardDTO['reel_plan'] },
      {
        ...draft,
        blueprint: {
          title: 'Broken',
          synopsis: 'S',
          reels: [{ ...layers, reel: 1, duration_sec: 5, dialogue: undefined as unknown as [] }],
        },
      },
      // P1-R12-01: Persisted settings.duration_sec containing an object MUST NOT crash React!
      {
        ...draft,
        settings: { ...draft.settings, duration_sec: { bad: 1 } as unknown as number },
      },
    ]
    for (const bad of cases) {
      cleanup()
      const onDiscard = vi.fn()
      render(<LocaleProvider>
        <StoryboardEditor board={bad} onSaved={vi.fn()} onShoot={vi.fn()} onDiscard={onDiscard} busy={false}/>
      </LocaleProvider>)
      expect(screen.getByRole('alert')).toBeTruthy()
    }
  })
})