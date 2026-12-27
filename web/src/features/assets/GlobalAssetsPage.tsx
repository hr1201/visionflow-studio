import { useState, type FormEvent } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Check, Globe2, Pencil, Search, Trash2, Upload, Image } from 'lucide-react'
import { api, ApiError } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import type { AssetDTO, AssetReferenceDTO, ProjectDTO } from '../../api/types'
import { useI18n } from '../../i18n'
import { Button, EmptyState, Modal, Tabs, Toast } from '../../design/primitives'

type Role='character'|'scene'
type Scope='all'|'global'|'project'
type Props={project?:ProjectDTO, role?:Role, onSelect?:(asset:AssetDTO)=>void,selected?:string[]}
type Dialog={action:'rename'|'delete'|'references',asset:AssetDTO}|{action:'upload'}

function References({items}:{items:AssetReferenceDTO[]}){
  const {t}=useI18n()
  return <div className="stack">{items.length===0&&t('暂无项目引用','No references')}
    {items.map(r=><div key={r.project_id} className="panel">
      <strong>{r.project_title}</strong> · {r.project_id}
      <p>{t('项目封面','Cover')} · {String(r.is_cover)}</p>
      <p>{t('任务','Jobs')} · {r.job_ids.join(', ')||'—'}</p>
      <p>{t('分镜','Storyboards')} · {r.storyboard_ids.join(', ')||'—'}</p>
    </div>)}
  </div>
}

export function AssetLibrary({project,role:fixed,onSelect,selected=[]}:Props){
  const {t,formatError}=useI18n()
  const [q,search]=useState('')
  const [role,filter]=useState<Role|'all'>(fixed??'all')
  const [scope,change]=useState<Scope>(project?'all':'global')
  const [dialog,setDialog]=useState<Dialog>()
  const assets=useStudioStore(s=>s.assets)
  const list=Object.values(assets).filter(a=>a.role!=='media'&&(a.project_id===null||a.project_id===project?.id)
    && (scope==='all'||a.scope===scope)&&(role==='all'||a.role===role)&&a.name.toLowerCase().includes(q.trim().toLowerCase()))
    .sort((a,b)=>b.created_at.localeCompare(a.created_at)||b.id.localeCompare(a.id))
  const names={upload:t('上传参考图','Upload reference'),rename:t('重命名','Rename'),delete:t('删除素材','Delete asset'),references:t('引用项目','References')}
  const roles={scene:t('场景','Scene'),character:t('角色','Character')}
  const action=useMutation({
    mutationFn:async({dialog:d,data}:{dialog:Dialog,data?:FormData})=>{
      if(d.action==='references')return (await api.references(d.asset.id)).items
      if(d.action==='delete')await api.deleteAsset(d.asset.id)
      if(d.action==='rename')await api.renameAsset(d.asset.id,String(data!.get('name')).trim())
      if(d.action==='upload'){
        const file=data!.get('file') as File
        await api.uploadAsset(project&&scope!=='global'?project.id:null,{file,name:String(data!.get('name')).trim()||file.name,role:data!.get('role') as Role})
      }
      setDialog(undefined)
    }
  })
  const quick=useMutation({mutationFn:async({asset,cover}:{asset:AssetDTO,cover:boolean})=>{
    if(cover)await api.patchProject(project!.id,{cover_asset_id:asset.id})
    else await api.promoteAsset(asset.id)
  }})
  function open(dialog:Dialog){
    action.reset()
    setDialog(dialog)
    if(dialog.action==='references')action.mutate({dialog})
  }
  function submit(e:FormEvent<HTMLFormElement>){
    e.preventDefault()
    action.mutate({dialog:dialog!,data:new FormData(e.currentTarget)})
  }
  const conflict=action.error instanceof ApiError&&action.error.status===409&&action.error.body.code==='ASSET_IN_USE'?action.error.body.details:null
  const promote=t('提升为全局素材','Promote to global')
  const cover=t('设为项目封面','Set project cover')
  const upload=<Button className="primary" onClick={()=>open({action:'upload'})}><Upload/>{names.upload}</Button>
  return <>
    <div className="row between heading">
      {project?<Tabs<Scope> value={scope} onChange={change} items={[[ 'all',t('全部','All')],['project',t('本项目','Project')],['global',t('全局','Global')]]}/>:<h1>{t('全局资产库','Global assets')}</h1>}
      {upload}
    </div>
    <div className="row between toolbar">
      {!fixed&&<Tabs<Role|'all'> value={role} onChange={filter} items={[[ 'all',t('全部','All')],['character',roles.character],['scene',roles.scene]]}/>}
      <label className="search"><Search/><input type="search" aria-label={t('搜索素材','Search assets')} placeholder={t('搜索素材…','Search assets…')} value={q} onChange={e=>search(e.target.value)}/></label>
    </div>
    {quick.error&&<Toast>{formatError(quick.error)}</Toast>}
    {!list.length&&<EmptyState><Image size={36}/><h3>{t('暂无参考图','No references here')}</h3>
      <p>{t('上传角色或场景参考图，拍摄时可用作 @Image1 / @Image2。','Upload characters or scenes to use as @Image1 / @Image2 when shooting.')}</p></EmptyState>}
    <div className="tiles assets">
      {list.map(a=><article key={a.id} className="tile">
        <div className="cover">
          <img src={a.url} alt={a.name} loading="lazy"/>
          <span className="badge">{a.scope==='global'&&<Globe2/>}{roles[a.role as Role]}</span>
        </div>
        <div className="tile-body stack">
          <h3>{a.name}</h3>
          <div className="row between muted"><span>{a.width} × {a.height}</span>
            <Button onClick={()=>open({action:'references',asset:a})}>{names.references} · {a.usage_count}</Button>
          </div>
          {onSelect&&<Button aria-pressed={selected.includes(a.id)} onClick={()=>onSelect(a)}>
            {selected.includes(a.id)?<Check/>:null}{t('设为参考图','Use reference')}</Button>}
        </div>
        <div className="row tile-foot">
          {project&&<Button className="icon" title={cover} aria-pressed={project.cover_asset_id===a.id} onClick={()=>quick.mutate({asset:a,cover:true})}><Image/></Button>}
          {a.scope==='project'&&<Button className="icon" title={promote} onClick={()=>quick.mutate({asset:a,cover:false})}><Globe2/></Button>}
          <Button className="icon" title={names.rename} onClick={()=>open({action:'rename',asset:a})}><Pencil/></Button>
          <Button className="icon" title={names.delete} onClick={()=>open({action:'delete',asset:a})}><Trash2/></Button>
        </div>
      </article>)}
    </div>
    {dialog&&<Modal title={names[dialog.action]} onClose={()=>setDialog(undefined)}>
      <form onSubmit={submit} className="stack">
        {dialog.action==='upload'&&<>
          <p className="muted">{project&&scope!=='global'?project.title:t('全局资产库','Global assets')} · JPEG / PNG / WebP · ≤ 20 MiB</p>
          <input aria-label={names.upload} type="file" name="file" required accept="image/jpeg,image/png,image/webp"/>
          <label>{t('用途','Role')}<select name="role" defaultValue={role==='all'?'character':role}>
            {(!fixed||fixed==='character')&&<option value="character">{roles.character}</option>}
            {(!fixed||fixed==='scene')&&<option value="scene">{roles.scene}</option>}
          </select></label>
        </>}
        {(dialog.action==='rename'||dialog.action==='upload')&&<label>{t('素材名称','Asset name')}<input name="name" required={dialog.action==='rename'} defaultValue={dialog.action==='rename'?dialog.asset.name:''}/></label>}
        {dialog.action==='delete'&&<p>{t('永久删除','Permanently delete')} “{dialog.asset.name}”?</p>}
        {action.error&&<Toast>{formatError(action.error)}</Toast>}
        {conflict&&'references' in conflict&&<><code>409 ASSET_IN_USE</code><References items={conflict.references}/></>}
        {dialog.action==='references'?action.data&&<References items={action.data}/>:<button className={dialog.action==='delete'?'danger':'primary'} disabled={action.isPending}>{names[dialog.action]}</button>}
      </form>
    </Modal>}
  </>
}

export function GlobalAssetsPage(){return <main className="hub"><AssetLibrary/></main>}
