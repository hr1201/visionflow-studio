import { useRef, useState } from 'react'
import { ArrowDown, ArrowUp, Film, Plus, Save, Scan, Scissors, Trash2 } from 'lucide-react'
import { api, ApiError, uuid } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import type { DubPlan, DubStep, JobPublicDTO, PrivacyItem, TimeRange } from '../../api/types'
import { useI18n } from '../../i18n'
import { PrivacyCanvas, timecode, type Box } from './PrivacyCanvas'

export type Narration = Pick<DubPlan, 'voice' | 'locale' | 'context' | 'show_hud'>

export function NarrationOptions({ value, onChange }: {
  value: Narration, onChange: (patch: Partial<Narration>) => void
}) {
  const { t } = useI18n()
  return <div className="stack">
    <div className="dub-fields">
      <label>{t('配音音色', 'Voice')}
        <input value={value.voice} required onChange={e => onChange({ voice: e.target.value })} />
      </label>
      <label>{t('步骤语言', 'Step language')}
        <select value={value.locale} onChange={e => onChange({ locale: e.target.value as DubPlan['locale'] })}>
          <option value="zh-CN">中文 · 第一步</option>
          <option value="en-US">English · Step 1</option>
        </select>
      </label>
      <label className="dub-check">
        <input type="checkbox" checked={value.show_hud} onChange={e => onChange({ show_hud: e.target.checked })} />
        {t('显示步骤角标', 'Show step overlay')}
      </label>
    </div>
    <label>{t('录屏背景说明', 'Recording context')}
      <textarea value={value.context} rows={2} onChange={e => onChange({ context: e.target.value })} />
    </label>
  </div>
}

function rangeValid(range: TimeRange, duration: number) {
  return range.start_sec >= 0 && range.start_sec < range.end_sec && range.end_sec <= duration
}

export function isPlanValid(plan: DubPlan) {
  const { privacy_items, cuts, steps, source_duration_sec: duration } = plan
  if (!plan.voice.trim() || ![...privacy_items, ...cuts, ...steps].every(range => rangeValid(range, duration))) return false
  if (!privacy_items.every(({ x, y, width, height }) =>
    x >= 0 && y >= 0 && width > 0 && height > 0 && x + width <= 1 && y + height <= 1)) return false
  const removals = [...cuts, ...privacy_items.filter(item => item.action === 'cut')].sort((a, b) => a.start_sec - b.start_sec)
  let removedUntil = 0
  for (const range of removals) {
    if (range.start_sec > removedUntil) break
    removedUntil = Math.max(range.end_sec, removedUntil)
  }
  return removedUntil < duration
}

function replaceAt<T>(values: T[], index: number, value: T) {
  return values.map((entry, i) => i === index ? value : entry)
}

function RangeEditor({ range, duration, onChange, onSeek, remove }: {
  range: TimeRange, duration: number, onChange: (value: TimeRange) => void, onSeek: () => void, remove: () => void
}) {
  const { t } = useI18n()
  const invalid = !rangeValid(range, duration)
  return <div className="dub-range">
    <button type="button" onClick={onSeek} title={t('跳转到开始时间', 'Seek to start')}>{timecode(range.start_sec)}</button>
    {(['start_sec', 'end_sec'] as const).map(key => <input key={key} type="number"
      aria-label={key === 'start_sec' ? t('开始秒数', 'Start in seconds') : t('结束秒数', 'End in seconds')}
      aria-invalid={invalid} min={0} max={duration} step="any" value={Number.isFinite(range[key]) ? range[key] : ''}
      onChange={e => onChange({ ...range, [key]: e.target.valueAsNumber })} />)}
    <button type="button" className="icon" aria-label={t('移除', 'Remove')} onClick={remove}><Trash2 /></button>
  </div>
}

type Props = {
  job: JobPublicDTO
  onRender: () => void
  onDirty: (value: boolean) => void
  onBusy: (value: boolean) => void
  archived: boolean
}

export function ReviewWorkbench({ job, onRender, onDirty, onBusy, archived }: Props) {
  const { t, formatError } = useI18n()
  const [saved, setSaved] = useState(job)
  const [plan, setPlan] = useState(job.dub_plan!)
  const [seek, setSeek] = useState<{ time: number }>()
  const [selected, setSelected] = useState('')
  const [tab, setTab] = useState(0)
  const [error, setError] = useState<unknown>()
  const [busy, setBusy] = useState(false)
  const list = useRef<HTMLDivElement>(null)
  const { privacy_items: masks, cuts, steps, source_duration_sec: duration } = plan
  const valid = isPlanValid(plan)
  const stale = job.state_revision > saved.state_revision
  const dirty = plan !== saved.dub_plan
  const actions = {
    mosaic: t('马赛克', 'Mosaic'), blur: t('高斯模糊', 'Blur'), cut: t('剪除', 'Cut'), ignore: t('忽略', 'Ignore'),
  }
  function change(patch: Partial<DubPlan>) {
    setPlan({ ...plan, ...patch })
    onDirty(true)
    setError(undefined)
  }
  function interval(time = 0): TimeRange {
    const start_sec = Math.min(Math.max(time, 0), Math.max(duration - 0.01, 0))
    return { start_sec, end_sec: Math.min(duration, start_sec + 3) }
  }
  function reveal(id: string) {
    setSelected(id)
    setTab(0)
    requestAnimationFrame(() => list.current?.querySelector('[data-selected=true]')?.scrollIntoView?.({ block: 'nearest' }))
  }
  function addMask(box: Box, time: number) {
    const id = uuid()
    change({ privacy_items: [...masks, { ...box, ...interval(time), id, label: t('隐私区域', 'Private area'), action: 'mosaic' }] })
    reveal(id)
  }
  function shift(index: number, delta: number) {
    const items = [...steps]
    const [item] = items.splice(index, 1)
    items.splice(index + delta, 0, item)
    change({ steps: items })
  }
  async function submit(render: boolean) {
    if (busy || stale || !valid) return
    onBusy(true)
    setBusy(true)
    setError(undefined)
    try {
      let revision = saved.state_revision
      if (!render || dirty || saved.status === 'done') {
        const { context, voice, locale, show_hud, privacy_items, cuts, steps } = plan
        const result = await api.dubReview(job.id, {
          expected_state_revision: revision, context, voice, locale, show_hud, privacy_items, cuts, steps,
        })
        setSaved(result)
        setPlan(result.dub_plan!)
        onDirty(false)
        revision = result.state_revision
      }
      if (render) {
        await api.dubRender(job.id, { expected_state_revision: revision })
        onRender()
      }
    } catch (e) {
      if (e instanceof ApiError && e.body?.code === 'PRIVACY_SCAN_FAILED') {
        onDirty(false)
        const refreshed = await api.job(job.id).catch(() => null)
        if (refreshed) {
          useStudioStore.setState(state => {
            const current = state.jobs[job.id]
            if (current && current.state_revision > refreshed.state_revision) return state
            return { jobs: { ...state.jobs, [job.id]: refreshed } }
          })
        }
      }
      setError(e)
    } finally {
      onBusy(false)
      setBusy(false)
    }
  }

  return <div className="stack">
    <fieldset className="stack dub-fieldset" disabled={busy}>
      <NarrationOptions value={plan} onChange={change} />
      <div className="dub-workbench">
        <div className="stack dub-player">
          <PrivacyCanvas plan={plan} onDraw={addMask} selected={selected} onSelect={item => reveal(item.id)} seek={seek} />
          <p className="muted"><Scan size={15} /> {t('在原片上拖动以添加隐私框，点击时间码定位。导出后才会应用遮罩。', 'Drag on the source to mark a private area. Click a timecode to seek. Masks apply on export.')}</p>
        </div>
        <div className="stack">
          <div className="row dub-tabs">
            {[t('隐私', 'Privacy'), t('裁剪', 'Cuts'), t('口播', 'Narration')].map((name, i) =>
              <button key={i} type="button" aria-pressed={tab === i} onClick={() => setTab(i)}>{name} · {[masks, cuts, steps][i].length}</button>)}
          </div>
          <div className="stack dub-list" ref={list}>
            {tab === 0 && masks.map((item, index) => {
              const patch = (value: Partial<PrivacyItem>) => change({ privacy_items: replaceAt(masks, index, { ...item, ...value }) })
              return <div className="stack dub-item" key={`${item.id}-${index}`} data-selected={selected === item.id}>
                <div className="grid2">
                  <input aria-label={t('隐私标签', 'Mask label')} value={item.label} onChange={e => patch({ label: e.target.value })} />
                  <select aria-label={t('打码方式', 'Privacy action')} value={item.action} onChange={e => patch({ action: e.target.value as PrivacyItem['action'] })}>
                    {Object.entries(actions).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
                  </select>
                </div>
                <RangeEditor range={item} duration={duration} onChange={patch}
                  onSeek={() => { setSelected(item.id); setSeek({ time: item.start_sec }) }}
                  remove={() => change({ privacy_items: masks.filter((_, i) => i !== index) })} />
                <details>
                  <summary>{t('框选范围', 'Box coordinates')}</summary>
                  <div className="grid2">
                    {(['x','y','width','height'] as const).map((key, i) =>
                      <label key={key}>{['X','Y',t('宽','Width'),t('高','Height')][i]}
                        <input type="number" min={0} max={1} step="any" value={Number.isFinite(item[key]) ? item[key] : ''}
                          onChange={e => patch({ [key]: e.target.valueAsNumber })} />
                      </label>)}
                  </div>
                </details>
              </div>
            })}
            {tab === 1 && cuts.map((cut, i) => <div className="dub-item" key={i}>
              <RangeEditor range={cut} duration={duration} onChange={range => change({ cuts: replaceAt(cuts, i, range) })}
                onSeek={() => setSeek({ time: cut.start_sec })} remove={() => change({ cuts: cuts.filter((_, index) => i !== index) })} />
            </div>)}
            {tab === 2 && steps.map((item, index) => {
              const patch = (value: Partial<DubStep>) => change({ steps: replaceAt(steps, index, { ...item, ...value }) })
              return <div key={`${item.id}-${index}`} className="stack dub-item">
                <div className="row">
                  <strong>{plan.locale === 'zh-CN' ? '第' + (index + 1) + '步' : 'Step ' + (index + 1)}</strong>
                  <button type="button" className="icon" disabled={!index} aria-label={t('上移', 'Move up')} onClick={() => shift(index, -1)}><ArrowUp /></button>
                  <button type="button" className="icon" disabled={index === steps.length - 1} aria-label={t('下移', 'Move down')} onClick={() => shift(index, 1)}><ArrowDown /></button>
                </div>
                <input aria-label={t('步骤标题', 'Step title')} value={item.title} onChange={e => patch({ title: e.target.value })} />
                <textarea aria-label={t('解说词', 'Narration text')} value={item.narration} rows={3} onChange={e => patch({ narration: e.target.value })} />
                <RangeEditor range={item} duration={duration} onChange={patch} onSeek={() => setSeek({ time: item.start_sec })}
                  remove={() => change({ steps: steps.filter((_, i) => i !== index) })} />
              </div>
            })}
          </div>
          {tab === 0 && <button type="button" onClick={() => addMask({ x: 0.25, y: 0.25, width: 0.5, height: 0.5 }, 0)}>
            <Plus />{t('添加隐私框', 'Add mask')}</button>}
          {tab === 1 && <button type="button" onClick={() => change({ cuts: [...cuts, interval()] })}>
            <Scissors />{t('添加剪除区间', 'Add cut')}</button>}
          {tab === 2 && <button type="button" onClick={() => change({ steps: [...steps, {
            ...interval(steps.at(-1)?.end_sec), id: uuid(), title: '', narration: '',
          }] })}><Plus />{t('添加步骤', 'Add step')}</button>}
        </div>
      </div>
      {!valid && <p role="alert">{t('请检查音色、时间区间与框选范围。必须保留部分原片。', 'Check the voice, intervals and box bounds. Keep at least part of the recording.')}</p>}
      {stale && <div role="alert">
        {t('审查版本已变化。载入新版本将丢弃本地修改。', 'Review changed. Loading the new version discards local edits.')}
        <button onClick={() => { setPlan(job.dub_plan!); setSaved(job); onDirty(false); setError(undefined) }}>{t('载入新版本', 'Load new version')}</button>
      </div>}
      {error != null && <p role="alert">{formatError(error)}</p>}
      <footer className="row dub-footer">
        <small className="muted">{dirty ? t('未保存', 'Unsaved') : t('已保存', 'Saved')} · v{saved.state_revision}</small>
        <button type="button" disabled={!valid || stale || !dirty} onClick={() => submit(false)}><Save />{t('保存审查', 'Save review')}</button>
        <button type="button" className="primary" disabled={!valid || stale || archived} onClick={() => submit(true)}>
          <Film />{t('保存并压制', 'Save & render')}</button>
      </footer>
    </fieldset>
  </div>
}

