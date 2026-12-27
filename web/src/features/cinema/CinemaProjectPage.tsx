import { useCallback, useEffect, useState } from 'react'
import { useLocation, useSearchParams } from 'react-router-dom'
import { Clapperboard, Save, Sparkles } from 'lucide-react'
import { api } from '../../api/client'
import type { AssetDTO, CinemaSettings, JobPublicDTO, NodeCode, ProjectDTO, StoryboardDTO } from '../../api/types'
import { useStudioStore } from '../../api/sse'
import { EmptyState, Modal, Studio, Toast } from '../../design/primitives'
import { useI18n } from '../../i18n'
import { AssetLibrary } from '../assets/GlobalAssetsPage'
import { AssetPickerModal } from '../assets/AssetPickerModal'
import { JobMonitor } from '../jobs/JobMonitor'
import { DirectorInspector, type Role } from './DirectorInspector'
import { SequelModal } from './SequelModal'
import { Releases } from './Releases'
import { StoryboardEditor } from './StoryboardEditor'
import './cinema.css'

function initialSettings(project:ProjectDTO):CinemaSettings {
  const {aspect_ratio, director_preset, style_bible, protagonist, locale} = project.default_settings
  return {
    title:project.title, script:'', duration_sec:25, cinema_mode:'native_extend',
    aspect_ratio, director_preset, style_bible, protagonist, locale,
    character_asset_id:null, scene_asset_id:null,
  }
}

export function CinemaProjectPage({ project }: { project:ProjectDTO }) {
  const { t, locale, catalog, formatError } = useI18n()
  const location = useLocation()
  const [search] = useSearchParams()
  const target = search.get('job')
  const [stage, setStage] = useState(target ? 3 : 0)
  const [settings,setSettings] = useState(() => initialSettings(project))
  const [batch, setBatch] = useState(false)
  const [picker, setPicker] = useState<Role>()
  const [history, setHistory] = useState<StoryboardDTO[]>([])
  const [board, setBoard] = useState<StoryboardDTO>()
  const [dirty, setDirty] = useState(false)
  const [editorVersion, setEditorVersion] = useState(0)
  const [confirm, setConfirm] = useState<StoryboardDTO|'direct'>()
  const [pending, setPending] = useState<'preview'|'shoot'|'save'|'reload'>()
  const [error, setError] = useState<unknown>()
  const [saved,setSaved] = useState(false)
  const [selected, setSelected] = useState<string | null>(target)
  const [node, setNode] = useState<NodeCode>()
  const [parent, setParent] = useState<JobPublicDTO>()
  const [release, setRelease] = useState<string>()
  const allJobs = useStudioStore(s => s.jobs)
  const jobs = Object.values(allJobs).filter(j => j.project_id===project.id)
    .sort((a,b) => b.created_at.localeCompare(a.created_at) || b.id.localeCompare(a.id))
  const current = selected ? jobs.find(j=>j.id===selected) : jobs[0]
  const archived = project.status==='archived'
  const busy = pending != null
  const stages = [
    t('概览与剧本','Overview & script'), t('参考资产','Assets'), t('导演分镜','Storyboard'),
    t('实拍监控','Production'), t('成片与续拍','Releases'),
  ]
  const {title,script,duration_sec,style_bible,protagonist,aspect_ratio,director_preset} = settings
  const films = batch ? script.split(/^[^\S\n]*---[^\S\n]*$/m).filter(s=>s.trim()).length : 1
  const validDuration = Number.isInteger(duration_sec) && duration_sec>=4 && duration_sec<=90
  const ready = !!title.trim() && !!script.trim() && !!director_preset.trim() && validDuration && !busy && !archived
  const refs = [settings.character_asset_id,settings.scene_asset_id].filter((x):x is string=>!!x)

  useEffect(() => {
    if (target) { setSelected(target); setStage(3); setNode(undefined) }
  }, [target,location.key])

  useEffect(() => {
    let live = true
    api.storyboards(project.id).then(({items}) => {
      if (!live) return
      setHistory(previous => [...previous, ...items.filter(i=>!previous.some(p=>p.id===i.id))])
      setBoard(previous => previous ?? items.find(i=>i.status==='draft') ?? items[0])
    }).catch(err => { if (live) setError(err) })
    return () => { live = false }
  }, [project.id])

  const updateBoard = useCallback((next:StoryboardDTO)=>{
    setHistory(list => list.some(b=>b.id===next.id)
      ? list.map(b=>b.id===next.id?next:b) : [next,...list])
    setBoard(next)
  },[])

  function change(next:Partial<CinemaSettings>) {
    setSettings(previous=>({...previous,...next}))
    setSaved(false)
  }

  function choose(asset:AssetDTO) {
    if(asset.role==='character') change({character_asset_id:asset.id})
    if(asset.role==='scene') change({scene_asset_id:asset.id})
    setPicker(undefined)
  }

  function monitor(id:string) {
    setSelected(id)
    setParent(undefined)
    setNode(undefined)
    setStage(3)
  }

  async function run(action:NonNullable<typeof pending>) {
    if (busy) return
    setPending(action)
    setError(undefined)
    try {
      if (action==='save') {
        await api.patchProject(project.id,{title, default_settings:{
          style_bible, protagonist, aspect_ratio, director_preset, locale:settings.locale,
        }})
        setSaved(true)
      } else if (action==='preview') {
        const draft = await api.preview(project.id,{settings})
        updateBoard(draft)
        setStage(2)
      } else if (action==='reload' && board) {
        const latest = await api.storyboard(board.id)
        setEditorVersion(value=>value+1)
        setDirty(false)
        updateBoard(latest)
      } else if (action==='shoot' && confirm) {
        const result = await api.shoot(project.id,confirm==='direct'
          ? {mode:'direct',settings,batch}
          : {mode:'storyboard',storyboard_id:confirm.id,expected_revision:confirm.revision,approved_blueprint:confirm.blueprint})
        if(confirm!=='direct') updateBoard({...confirm,status:'approved'})
        monitor(result.job_ids[0])
      }
    } catch(err) {
      setError(err)
    } finally {
      setConfirm(undefined)
      setPending(undefined)
    }
  }

  const inspection = stage===3 ? current : stage===4 ? jobs.find(j=>j.id===release) ?? jobs.find(j=>j.media_url) : undefined
  const inspector = <DirectorInspector settings={stage===2 && board ? board.settings : settings} change={change}
    locked={stage>1 || busy || archived} pick={setPicker} job={inspection} node={stage===3?node:undefined}/>

  return <Studio project={project} stages={stages} stage={stage} onStage={setStage} inspector={inspector}>
    <div className="stack vf-cinema">
      <div className="row between">
        <h1>{stages[stage]}</h1>
        <span className="badge">{archived ? t('已归档','Archived') : t('电影长片','Cinema')}</span>
      </div>
      <Toast>{error != null && formatError(error)}</Toast>
      {stage===0 && <section className="panel stack">
        <div className="row between">
          <strong className="amber">{t('影片企划','Film brief')}</strong>
          <span className="badge">{aspect_ratio} · {duration_sec}s</span>
        </div>
        <fieldset className="stack" disabled={busy || archived}>
          <label>{t('片名','Title')}<input value={title} onChange={e=>change({title:e.target.value})}/></label>
          <label>{t('剧本','Script')}
            <textarea rows={9} value={script} onChange={e=>change({script:e.target.value})}
              placeholder={t('写下场景、动作、镜头和对白…','Describe the scene, action, camera and dialogue…')}/>
          </label>
          <label className="row">
            <input type="checkbox" checked={batch} onChange={e=>setBatch(e.target.checked)}/>
            {t('批量拍摄（用独立一行 --- 分隔）','Batch shoot (separate scripts with --- on its own line)')}
          </label>
          <div className="grid2">
            <label>{t('世界观与画风圣经','World & style bible')}
              <textarea rows={4} value={style_bible} onChange={e=>change({style_bible:e.target.value})}/>
            </label>
            <label>{t('主角固定设定','Protagonist')}
              <textarea rows={4} value={protagonist} onChange={e=>change({protagonist:e.target.value})}/>
            </label>
          </div>
        </fieldset>
        <div className="row">
          <button disabled={busy || archived || !title.trim() || !director_preset.trim()} onClick={()=>run('save')}>
            <Save size={15}/>{saved ? t('已保存','Saved') : t('保存片名与项目默认值','Save title & defaults')}
          </button>
          <button onClick={()=>setStage(1)}>{t('选择参考图','Choose references')} · {refs.length}</button>
        </div>
        <small className="muted">{t('预演会将剧本保存为分镜草稿，不消耗视频额度。','Preview saves your script in a storyboard draft without using video credits.')}</small>
        {!validDuration && <span role="alert">{catalog.error.INVALID_DURATION}</span>}
        {dirty && <span className="amber">{t('请先处理未保存的分镜修改。','Resolve unsaved storyboard edits first.')}</span>}
        <div className="row">
          <button disabled={!ready || !films} onClick={()=>setConfirm('direct')}>
            <Clapperboard size={16}/>{t('直接拍摄','Shoot directly')} · {films}
          </button>
          {!batch && <button className="primary" disabled={!ready || dirty} onClick={()=>run('preview')}>
            <Sparkles size={16}/>{pending==='preview'?t('正在编排…','Planning…'):t('AI 导演预演','AI storyboard preview')}
          </button>}
        </div>
      </section>}
      {stage===1 && <AssetLibrary project={project} selected={refs} onSelect={choose}/>}
      <section className="panel stack" style={stage===2?undefined:{display:'none'}}>
        {board ? <>
          <div className="row">
            <label className="vf-history">{t('分镜版本','Storyboards')}
              <select disabled={busy || dirty} value={board.id} onChange={e=>setBoard(history.find(b=>b.id===e.target.value))}>
                {history.map(b=><option key={b.id} value={b.id}>
                  {b.blueprint.title} · {b.status==='draft'?t('草稿','Draft'):b.status==='approved'?t('已批准','Approved'):t('已替换','Superseded')} · {new Date(b.created_at).toLocaleString(locale)}
                </option>)}
              </select>
            </label>
            <button disabled={busy || dirty} onClick={()=>run('reload')}>{t('刷新','Refresh')}</button>
          </div>
          <details>
            <summary>{t('查看原始剧本','Source script')}</summary>
            <p className="whitespace-pre-wrap">{board.settings.script}</p>
            <button disabled={busy || archived} onClick={()=>{
              if (settings.script && settings.script!==board.settings.script && !window.confirm(t('替换当前企划中的剧本和设置？','Replace the script and settings in your current brief?'))) return
              change({...board.settings,cinema_mode:'native_extend'})
              setBatch(false)
              setStage(0)
            }}>{t('载入企划编辑','Load into brief')}</button>
          </details>
          <StoryboardEditor key={board.id+':'+editorVersion} board={board} onSaved={updateBoard}
            onDirty={setDirty} onDiscard={()=>run('reload')} busy={busy || archived} onShoot={setConfirm}/>
        </> : <EmptyState><button onClick={()=>setStage(0)}>{t('从剧本生成分镜','Create a storyboard from your script')}</button></EmptyState>}
      </section>
      {stage===3 && <>
        <label>{t('拍摄任务','Production job')}
          <select value={current?.id ?? ''} onChange={e=>monitor(e.target.value)}>
            {!current && <option value="">{t('选择任务','Choose a job')}</option>}
            {jobs.map(j=><option key={j.id} value={j.id}>{j.title} · {catalog.jobStatus[j.status]} · {j.id}</option>)}
          </select>
        </label>
        {current ? <>
          <JobMonitor key={current.id} job={current} onNode={setNode}/>
          <div className="vf-shots">{current.shot_items.map(shot=>
            <div key={shot.reel} className="panel stack">
              {shot.preview_url && <img src={shot.preview_url} alt=""/>}
              <span>{t('第 '+shot.reel+' 幕','Reel '+shot.reel)} · {shot.duration_sec}s</span>
            </div>)}</div>
          {current.media_url && <button className="primary" onClick={()=>{setRelease(current.id);setStage(4)}}>{t('查看成片','View release')}</button>}
        </> : <EmptyState>{selected?t('等待任务同步，或选择其他任务。','Waiting for this job. You can select another above.'):t('尚无任务','No jobs yet')}</EmptyState>}
      </>}
      {stage===4 && <Releases jobs={jobs} archived={archived} initialId={release} onSelect={setRelease} onSequel={setParent}/>}
    </div>
    {picker && <AssetPickerModal role={picker} project={project} onSelect={choose} onClose={()=>setPicker(undefined)}/>}
    {parent && <SequelModal parent={parent} onAccepted={monitor} onClose={()=>setParent(undefined)}/>}
    {confirm && <Modal title={t('确认开拍','Confirm shoot')} onClose={()=>!busy && setConfirm(undefined)}>
      <strong>{confirm==='direct'?title:confirm.blueprint.title}</strong>
      <p className="amber">{t('本次拍摄将调用视频服务，可能产生费用。','This submits video generation and may incur charges.')}</p>
      <button className="primary" disabled={busy || archived} onClick={()=>run('shoot')}>
        {t('确认拍摄','Confirm generation')} · {confirm==='direct'?films:1}
      </button>
    </Modal>}
  </Studio>
}
