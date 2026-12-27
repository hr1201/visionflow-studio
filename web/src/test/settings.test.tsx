import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { SettingsModal } from '../features/settings/SettingsModal'

const mask = '********'

async function openSettings(base = 'https://video.example/v1') {
  const settings = {
    gemini: { model: 'writer', keys_masked: [mask], proxies_masked: [mask] },
    video: { model: 'video', api_base: base, cooldown_sec: 60, api_key_masked: mask },
    llm: { model: 'fallback', api_base: 'https://example.org', api_key_masked: mask },
    tts: { proxy_masked: mask },
  }
  const fetcher = vi.fn<typeof fetch>(async url => Response.json(String(url).endsWith('/test-video-provider')
    ? {ok:true,provider:'video',latency_ms:12} : settings))
  vi.stubGlobal('fetch', fetcher)
  const close = vi.fn()
  render(<QueryClientProvider client={new QueryClient()}><SettingsModal onClose={close}/></QueryClientProvider>)
  const form = (await screen.findByDisplayValue('writer')).closest('form')!
  const input = (name:string) => form.elements.namedItem(name) as HTMLInputElement
  const change = (name:string, value:string) => fireEvent.change(input(name), {target:{value}})
  return {form, fetcher, close, input, change}
}

it('never PUTs masks from the settings form, including pasted masks and mixed pools', async () => {
  const {form, fetcher, close} = await openSettings('')
  for (const field of ['keys', 'proxies', 'videoKey', 'llmKey', 'tts']) {
    const input = form.elements.namedItem(field) as HTMLInputElement
    expect(input.placeholder).toBe(mask)
    expect(input.value).toBe('')
    fireEvent.change(input, { target: { value: field === 'keys' ? 'replacement\n' + mask : ' ' + mask + ' ' } })
  }
  fireEvent.submit(form)
  await waitFor(() => expect(close).toHaveBeenCalledOnce())
  const [url, init] = fetcher.mock.calls[1]
  expect(url).toBe('/api/settings')
  expect(init?.method).toBe('PUT')
  expect(JSON.parse(String(init?.body))).toEqual({
    gemini: { model: 'writer' },
    video: { model: 'video', api_base: '', cooldown_sec: 60 },
    llm: { model: 'fallback', api_base: 'https://example.org' },
  })
})

it('clears only the affected draft key on each origin change, including changes between unsaved origins', async () => {
  const {form, fetcher, close, input, change} = await openSettings()
  change('videoKey','video-draft')
  change('llmKey','llm-draft')
  change('base','https://VIDEO.example:443/v2')
  change('llmBase','https://example.org/new-path')
  expect(input('videoKey')).toHaveValue('video-draft')
  expect(input('llmKey')).toHaveValue('llm-draft')
  change('base','https://video.example:8443/v2')
  expect(input('videoKey')).toHaveValue('')
  expect(input('llmKey')).toHaveValue('llm-draft')
  change('videoKey','other-draft')
  change('base','https://new.example')
  change('llmBase','http://example.org')
  expect(input('videoKey')).toHaveValue('')
  expect(input('llmKey')).toHaveValue('')
  fireEvent.submit(form)
  await waitFor(() => expect(close).toHaveBeenCalledOnce())
  const saved = JSON.parse(String(fetcher.mock.calls[1][1]?.body))
  expect(saved.video).not.toHaveProperty('api_key')
  expect(saved.llm).not.toHaveProperty('api_key')
})

it.each([
  ['https://VIDEO.example:443/path', '', undefined],
  ['https://other.example', '', ''],
  ['https://other.example', '********', ''],
  ['https://other.example', 'new-key', 'new-key'],
  ['invalid', '', ''],
])('tests %s with draft "%s" without forwarding a mask or reusing credentials across origins', async (base, draft, expected) => {
  const {fetcher, change} = await openSettings()
  change('base',base)
  change('videoKey',draft)
  fireEvent.click(screen.getByRole('button', {name:'测试视频引擎'}))
  await screen.findByText(/video · 12 ms/)
  const [url, init] = fetcher.mock.calls[1]
  expect(url).toBe('/api/settings/test-video-provider')
  const payload = JSON.parse(String(init?.body))
  expect(payload.api_base).toBe(base)
  expect(payload.api_key).toBe(expected)
})
