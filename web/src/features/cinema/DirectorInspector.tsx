import { ImagePlus, SlidersHorizontal, X } from 'lucide-react'
import type { CinemaSettings, JobPublicDTO, NodeCode } from '../../api/types'
import { useStudioStore } from '../../api/sse'
import { useI18n } from '../../i18n'

export type Role = 'character'|'scene'

interface Props {
  settings: CinemaSettings
  change: (next: Partial<CinemaSettings>) => void
  pick: (role:Role) => void
  locked: boolean
  job?: JobPublicDTO
  node?: NodeCode
}

export function DirectorInspector({ settings, change, pick, locked, job, node }:Props) {
  const {t, catalog, formatStepDetail} = useI18n()
  const assets = useStudioStore(s => s.assets)
  const selected = job?.steps.find(s => s.node === (node ?? job.active_node))
  return <div className="stack">
    <h3 className="row amber"><SlidersHorizontal size={16}/>{t('导演控制台','Director')}</h3>
    {job ? <>
      <strong>{job.title}</strong>
      <p className="muted">{job.cinema_mode === 'storyboard_i2v' ? t('经典分镜','Classic storyboard') : t('原生音画','Native audio & video')}</p>
      <span className="badge">{catalog.jobStatus[job.status]} · {job.progress}%</span>
      {selected && <div className="panel stack">
        <strong>{catalog.node[selected.node]} · {selected.progress}%</strong>
        <progress value={selected.progress} max={100}/>
        <span>{formatStepDetail(selected)}</span>
      </div>}
      {job.failed_reel != null && <span className="amber">{t('失败幕次','Failed reel')} · {job.failed_reel}</span>}
      {job.parent_title && <p>{t('母片','Parent')} · {job.parent_title} · v{job.parent_revision}</p>}
      {job.actual_duration != null && <p>{t('成片时长','Runtime')} · {job.actual_duration.toFixed(2)}s</p>}
      <small className="muted">{job.id}</small>
    </> : <>
      <fieldset className="stack" disabled={locked}>
        <label>{t('时长（4–90 秒）','Duration (4–90 s)')}
          <input type="number" min={4} max={90} required step={1}
            value={settings.duration_sec || ''} onChange={e => change({duration_sec:Number(e.target.value)})}/>
        </label>
        <label>{t('画幅','Aspect ratio')}
          <select value={settings.aspect_ratio}
            onChange={e=>change({aspect_ratio:e.target.value as CinemaSettings['aspect_ratio']})}>
            {['16:9','9:16','21:9','1:1','4:3','3:4'].map(r=><option key={r}>{r}</option>)}
          </select>
        </label>
        <label>{t('导演预设 ID','Director preset ID')}
          <input value={settings.director_preset} onChange={e=>change({director_preset:e.target.value})}/>
        </label>
        <label>{t('剧本语言','Script language')}
          <select value={settings.locale} onChange={e=>change({locale:e.target.value as CinemaSettings['locale']})}>
            <option value="zh-CN">中文</option><option value="en-US">English</option>
          </select>
        </label>
      </fieldset>
      <strong className="cyan">{t('参考图槽位','Reference slots')}</strong>
      {settings.cinema_mode === 'storyboard_i2v' && (
        <small className="muted">
          {t('经典分镜模式由逐镜关键帧驱动，不使用参考图槽位。','Classic storyboard mode generates per-shot keyframes and does not use reference slots.')}
        </small>
      )}
      {(['character','scene'] as const).map(role => {
        const field = role==='character' ? 'character_asset_id' : 'scene_asset_id'
        const id = settings[field]
        const asset = id && assets[id]
        const label = role==='character' ? t('角色','Character') : t('场景','Scene')
        const hasChar = !!settings.character_asset_id
        const slot = role==='character' ? '@Image1' : (hasChar ? '@Image2' : '@Image1')
        const slotDisabled = locked || settings.cinema_mode === 'storyboard_i2v'
        return <div key={role} className="vf-ref">
          <button disabled={slotDisabled} onClick={()=>pick(role)}>
            {asset ? <img src={asset.url} alt=""/> : <ImagePlus size={16}/>}
            <span><small className="cyan">{slot}</small> · {label}{id && ' · '+(asset ? asset.name : id)}</span>
          </button>
          {id && !locked && <button className="icon" aria-label={t('移除','Remove')+' '+label}
            onClick={()=>change({[field]:null})}><X size={15}/></button>}
        </div>
      })}
    </>}
  </div>
}
