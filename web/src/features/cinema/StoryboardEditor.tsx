import { useEffect, useState } from 'react'
import { Check, Clapperboard, Plus, Trash2 } from 'lucide-react'
import { api } from '../../api/client'
import type { Blueprint, BlueprintReel, DialogueItem, StoryboardDTO } from '../../api/types'
import { useI18n } from '../../i18n'

const layers = [
  ['subject','主体','Subject'], ['environment','环境','Environment'],
  ['action','动作','Action'], ['camera','运镜','Camera'],
  ['lighting','光影','Lighting'], ['sound','声音','Sound'],
] as const

function validTime(cue: DialogueItem, duration: number) {
  return cue.start_sec >= 0 && cue.end_sec > cue.start_sec && cue.end_sec <= duration
}

function clock(sec:number) {
  return [Math.floor(sec/60),sec%60].map(x => String(x).padStart(2,'0')).join(':')
}

interface Props {
  board: StoryboardDTO
  busy: boolean
  onSaved: (board: StoryboardDTO) => void
  onShoot: (board: StoryboardDTO) => void
  onDirty?: (dirty: boolean) => void
  onDiscard?: () => void
}

export function StoryboardEditor({ board, busy, onSaved, onShoot, onDirty, onDiscard }: Props) {
  const { t, formatError } = useI18n()
  const [index, setIndex] = useState(0)
  const [blueprint, setBlueprint] = useState(board.blueprint)
  const [saved, setSaved] = useState({ revision: board.revision, blueprint: board.blueprint })
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<unknown>()

  // P1-R11-01 & P1-R12-01: Defensively validate nested storyboard & settings structures so malformed persisted JSON
  // (including object settings.duration_sec or non-string fields) renders a recoverable alert instead of crashing React!
  const rawReels = Array.isArray(blueprint?.reels) ? blueprint.reels : null
  const rawPlan = Array.isArray(board?.reel_plan) ? board.reel_plan : null
  const rawDuration = board?.settings?.duration_sec
  const validSettings =
    board?.settings == null ||
    (typeof board.settings === 'object' &&
      !Array.isArray(board.settings) &&
      (rawDuration === undefined || rawDuration === null || (typeof rawDuration === 'number' && Number.isFinite(rawDuration))))
  const validReels =
    rawReels != null &&
    rawReels.length > 0 &&
    rawReels.every(
      r =>
        r != null &&
        typeof r === 'object' &&
        typeof r.reel === 'number' &&
        Number.isFinite(r.reel) &&
        typeof r.duration_sec === 'number' &&
        Number.isFinite(r.duration_sec) &&
        layers.every(([field]) => r[field] === undefined || r[field] === null || typeof r[field] === 'string') &&
        Array.isArray(r.dialogue) &&
        r.dialogue.every(
          d =>
            d != null &&
            typeof d === 'object' &&
            (d.speaker === undefined || d.speaker === null || typeof d.speaker === 'string') &&
            (d.text === undefined || d.text === null || typeof d.text === 'string') &&
            typeof d.start_sec === 'number' &&
            typeof d.end_sec === 'number',
        ),
    )
  const validPlan =
    rawPlan != null &&
    rawPlan.length > 0 &&
    rawPlan.every(
      p =>
        p != null &&
        typeof p === 'object' &&
        typeof p.reel === 'number' &&
        Number.isFinite(p.reel) &&
        typeof p.duration_sec === 'number' &&
        Number.isFinite(p.duration_sec),
    )
  const safeIndex = validReels && index >= 0 && index < rawReels.length ? index : 0
  const reel = validReels ? rawReels[safeIndex] : undefined
  const storyboardMalformed = !validSettings || !validReels || !validPlan || !reel

  const dirty = !storyboardMalformed && blueprint !== saved.blueprint
  const invalid = validReels
    ? rawReels.find(r => r.dialogue.some(d => !validTime(d, r.duration_sec)))
    : undefined
  const editable = !storyboardMalformed && board.status === 'draft' && board.settings?.cinema_mode === 'native_extend'
  const limit = board.settings?.locale === 'zh-CN' ? 3.5 : 16

  useEffect(() => {
    onDirty?.(dirty)
    if (!dirty) return
    function warn(e:BeforeUnloadEvent) {
      e.preventDefault()
      e.returnValue = true
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty, onDirty])

  // A single write owns each expected_revision. Edits made during the request
  // stay in the live blueprint and are saved against the acknowledged revision.
  useEffect(() => {
    if (!editable || !dirty || invalid || saving || error) return
    const timer = window.setTimeout(async () => {
      setSaving(true)
      try {
        const updated = await api.patchStoryboard(board.id, {
          expected_revision: saved.revision, blueprint,
        })
        setSaved({revision:updated.revision, blueprint})
        onSaved(updated)
      } catch (err) {
        setError(err)
      } finally {
        setSaving(false)
      }
    }, 450)
    return () => clearTimeout(timer)
  }, [editable, dirty, invalid, saving, error, board.id, saved.revision, blueprint, onSaved])

  if (storyboardMalformed || !reel || !rawPlan) {
    return <div className="stack">
      <div role="alert" className="vf-shootbar">
        <span>{t('分镜数据结构损坏或不完整，请丢弃后重新生成预览。', 'Storyboard data is malformed or incomplete; discard and regenerate preview.')}</span>
        {onDiscard && <button type="button" onClick={onDiscard}>{t('丢弃并重新生成', 'Discard & regenerate')}</button>}
      </div>
    </div>
  }

  function edit(changes:Partial<Blueprint>) {
    setError(undefined)
    setBlueprint({ ...blueprint, ...changes })
  }
  function editReel(changes:Partial<BlueprintReel>) {
    edit({reels:blueprint.reels.map(r => r === reel ? {...r, ...changes} : r)})
  }
  function editLine(line:DialogueItem, changes:Partial<DialogueItem>) {
    editReel({dialogue:reel!.dialogue.map(d => d === line ? {...d,...changes} : d)})
  }
  function addLine() {
    const start_sec = Math.min(Math.max(0,...reel!.dialogue.map(d => d.end_sec || 0)),reel!.duration_sec-1)
    editReel({dialogue:[...reel!.dialogue, {
      start_sec, end_sec:Math.min(reel!.duration_sec,start_sec+3), text:'', speaker:'',
    }]})
  }

  const safeWriterUsed = typeof board.writer_used === 'string' ? board.writer_used : ''
  const safeAspect = typeof board.effective_aspect_ratio === 'string' ? board.effective_aspect_ratio : ''
  const safeWriterNote = typeof board.writer_note === 'string' ? board.writer_note : ''
  const safeDuration =
    typeof board.settings?.duration_sec === 'number' && Number.isFinite(board.settings.duration_sec)
      ? board.settings.duration_sec
      : rawPlan.reduce((sum, p) => sum + p.duration_sec, 0)

  return <div className="stack">
    <div className="row">
      <strong className="amber">AI · {safeWriterUsed}</strong>
      <span className="badge">{safeAspect}</span>
      <span className="badge">{safeDuration}s</span>
      {board.is_fallback && <span className="amber">{t('已使用备用编剧','Fallback writer')}</span>}
      {safeWriterNote && <small className="muted">{safeWriterNote}</small>}
    </div>
    <fieldset className="stack" disabled={!editable || busy}>
      <label>{t('片名','Film title')}
        <input value={typeof blueprint.title === 'string' ? blueprint.title : ''} onChange={e => edit({title:e.target.value})}/>
      </label>
      <label>{t('故事梗概','Synopsis')}
        <textarea rows={2} value={typeof blueprint.synopsis === 'string' ? blueprint.synopsis : ''} onChange={e => edit({synopsis:e.target.value})}/>
      </label>
    </fieldset>
    <div role="tablist" aria-label={t('分幕时间线','Reel timeline')} className="vf-reels">
      {rawPlan.map((plan,i) => {
        const start = rawPlan.slice(0,i).reduce((sum,r) => sum+r.duration_sec,0)
        return <button key={plan.reel} role="tab" aria-selected={safeIndex===i}
          onClick={() => setIndex(i)} style={{flexGrow:plan.duration_sec}}>
          <strong>{t('第 '+plan.reel+' 幕','Reel '+plan.reel)} · {plan.duration_sec}s</strong>
          <span>{clock(start)}–{clock(start+plan.duration_sec)}</span>
          {plan.mode === 'extend' && <small>@Video1</small>}
        </button>
      })}
    </div>
    <fieldset disabled={!editable || busy} className="stack" key={reel.reel}>
      <div className="grid2">
        {layers.map(([field,zh,en],i) =>
          <label key={field}>
            <span><span className="amber">0{i+1}</span>　{t(zh,en)}</span>
            <textarea rows={3} value={reel[field] ?? ''} onChange={e => editReel({[field]:e.target.value})}/>
          </label>)}
      </div>
      <div className="row">
        <h3>{t('台词节拍','Dialogue cadence')}</h3>
        {editable && <button onClick={addLine}><Plus size={15}/>{t('添加台词','Add cue')}</button>}
      </div>
      {!reel.dialogue.length && <p className="muted">{t('本幕无台词','No dialogue in this reel')}</p>}
      {reel.dialogue.map((line,i) => {
        const ok = validTime(line,reel.duration_sec)
        const lineText = typeof line.text === 'string' ? line.text : ''
        const speed = ok ? Array.from(lineText.replace(/\s/gu,'')).length/(line.end_sec-line.start_sec) : 0
        const tone = speed > limit ? 'fast' : speed > limit*.85 ? 'near' : 'ok'
        return <div className="vf-cue" key={i}>
          <label>{t('说话人','Speaker')}
            <input value={line.speaker ?? ''} onChange={e => editLine(line,{speaker:e.target.value})}/>
          </label>
          {(['start_sec','end_sec'] as const).map(field =>
            <label key={field}>{field === 'start_sec' ? t('开始 (s)','In (s)') : t('结束 (s)','Out (s)')}
              <input type="number" step="any" min={0} max={reel.duration_sec} aria-invalid={!ok}
                value={Number.isFinite(line[field]) ? line[field] : ''}
                onChange={e => editLine(line,{[field]:e.target.valueAsNumber})}/>
            </label>)}
          <button className="icon danger" aria-label={t('删除台词','Remove cue')}
            onClick={() => editReel({dialogue:reel.dialogue.filter(d => d !== line)})}>
            <Trash2 size={15}/>
          </button>
          <label className="vf-cue-text">
            <span className="row">{t('台词','Dialogue')}
              {ok && <span className={'vf-rate '+tone}>
                {speed.toFixed(1)} / {limit} {t('字/秒','chars/s')}{speed>limit && t(' · 语速过快',' · Too fast')}
              </span>}
            </span>
            <textarea rows={2} value={lineText} onChange={e => editLine(line,{text:e.target.value})}/>
          </label>
        </div>
      })}
    </fieldset>
    {editable && <div className="vf-shootbar">
      {invalid ? <span role="alert">{t('请修正台词区间 · 第 '+invalid.reel+' 幕','Correct cue timing · Reel '+invalid.reel)} (0–{invalid.duration_sec}s)</span>
        : error != null ? <div role="alert">{formatError(error)} <button onClick={() => setError(undefined)}>{t('重试','Retry')}</button></div>
        : <small className="row muted">{dirty ? t('保存中…','Saving…') :
          <><Check size={14}/>{t('已保存','Saved')} · v{saved.revision}</>}</small>}
      {dirty && !saving && onDiscard && <button onClick={onDiscard}>{t('放弃更改','Discard edits')}</button>}
      <button className="primary" disabled={!!invalid || dirty || saving || busy}
        onClick={() => onShoot({ ...board, revision:saved.revision, blueprint })}>
        <Clapperboard size={16}/>{t('按此分镜正式开拍','Shoot this storyboard')}
      </button>
    </div>}
  </div>
}
