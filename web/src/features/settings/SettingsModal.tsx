import { useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { PlugZap, Save } from 'lucide-react'
import { api, isMask } from '../../api/client'
import { useStudioStore } from '../../api/sse'
import { DouyinAccountPanel } from '../publish/DouyinAccountPanel'
import type { SettingsPublicDTO, SettingsPut } from '../../api/types'
import { Button, Modal, Tabs, Toast } from '../../design/primitives'
import { useI18n } from '../../i18n'

function providerOrigin(base?:string|null){
  if(!base)return null
  try {
    const url=new URL(base)
    return ['http:','https:'].includes(url.protocol)?url.origin:null
  } catch {
    return null
  }
}

function readForm(form:HTMLFormElement):Required<SettingsPut>{
  const fields=new FormData(form)
  const get=(key:string)=>String(fields.get(key)??'').trim()
  const list=(key:string)=>{
    const values=get(key).split(/[\n,]+/).map(s=>s.trim()).filter(Boolean)
    return values.length && !values.some(isMask) ? values : undefined
  }
  const secret=(key:string)=>fields.has('clear-'+key)?null:isMask(get(key))?undefined:get(key)||undefined
  return {
    gemini:{model:get('gemini'),keys:list('keys'),proxies:fields.has('clear-proxies')?[]:list('proxies')},
    video:{model:get('video'),api_base:get('base'),api_key:secret('videoKey'),cooldown_sec:Number(get('cooldown'))},
    llm:{model:get('llm'),api_base:get('llmBase')||null,api_key:get('llmBase')?secret('llmKey'):undefined},
    tts:{proxy:secret('tts')}
  }
}

function SettingsForm({settings:s,onClose}:{settings:SettingsPublicDTO,onClose:()=>void}){
  const {t,formatError}=useI18n()
  const ref=useRef<HTMLFormElement>(null)
  const origins=useRef({videoKey:providerOrigin(s.video.api_base),llmKey:providerOrigin(s.llm.api_base)})
  function changeBase(name:'videoKey'|'llmKey',base:string){
    const origin=providerOrigin(base)
    if(!origin || origin!==origins.current[name]){
      const input=ref.current?.elements.namedItem(name) as HTMLInputElement|null
      if(input)input.value=''
    }
    origins.current[name]=origin
  }
  const [confirm,setConfirm]=useState(false)
  const client=useQueryClient()
  const action=useMutation({
    mutationFn:async(kind:'save'|'gemini'|'video'|'clear')=>{
      const body=readForm(ref.current!)
      if(kind==='gemini')return api.testGemini({model:body.gemini.model,keys:body.gemini.keys})
      if(kind==='video'){
        const {model,api_base,api_key}=body.video
        const origin=providerOrigin(api_base)
        const keepSaved=origin && origin===providerOrigin(s.video.api_base) && api_key!==null
        return api.testVideo({model,api_base,api_key:api_key??(keepSaved?undefined:'')})
      }
      const next=kind==='clear'?await api.clearGemini():await api.saveSettings(body)
      client.setQueryData(['settings'],next)
      if(kind==='save')onClose()
      else {
        const keys=ref.current?.elements.namedItem('keys') as HTMLTextAreaElement|null
        if(keys)keys.value=''
        setConfirm(false)
      }
      return null
    }
  })
  const clear=(name:string)=><label className="row"><input type="checkbox" name={'clear-'+name}/>{t('清除已存值','Clear saved value')}</label>
  const key=(name:string,label:string,mask:string|null)=><div className="stack">
    <label>{label}<input autoComplete="new-password" name={name} type="password" placeholder={mask??''}/></label>
    {mask&&clear(name)}
  </div>
  return <form ref={ref} autoComplete="off" className="stack settings" onSubmit={e=>{e.preventDefault();action.mutate('save')}}>
    <p className="muted">{t('接口来源不变时，密钥和代理留空表示保留。每行填写一项，填写后将替换整个列表。','Leave secrets blank to keep them for the same provider origin. Enter one item per line to replace an entire list.')}</p>
    <fieldset inert={action.isPending} className="stack">
      <h3>Gemini</h3>
      <label>{t('编剧模型','Writer model')}<input name="gemini" defaultValue={s.gemini.model} required/></label>
      <div className="grid2">
        <label>{t('密钥池','API keys')} · {s.gemini.keys_masked.length}<textarea name="keys" spellCheck={false} placeholder={s.gemini.keys_masked.join('\n')}/></label>
        <div className="stack"><label>{t('代理池','Proxies')} · {s.gemini.proxies_masked.length}<textarea name="proxies" spellCheck={false} placeholder={s.gemini.proxies_masked.join('\n')}/></label>
        {!!s.gemini.proxies_masked.length&&clear('proxies')}</div>
      </div>
      <div className="row">
        <Button onClick={()=>action.mutate('gemini')}><PlugZap/>{t('测试 Gemini','Test Gemini')}</Button>
        <Button className="danger" onClick={()=>confirm?action.mutate('clear'):setConfirm(true)}>
          {confirm?t('确认清除并停用环境密钥','Confirm clearing and disabling environment keys'):t('清除 Gemini','Clear Gemini')}
        </Button>
        {confirm&&<Button onClick={()=>setConfirm(false)}>{t('取消','Cancel')}</Button>}
      </div>
      <h3>{t('视频引擎','Video provider')}</h3>
      <p className="muted">{t('更改视频或语言模型接口的协议、主机或端口后，请重新输入密钥，否则保存时会清除原密钥。','If you change the video or LLM protocol, host or port, enter a new key. Saving without one removes the previous key.')}</p>
      <label>{t('视频接口地址','Video API base')}<input name="base" type="url" defaultValue={s.video.api_base} onChange={e=>changeBase('videoKey',e.target.value)}/></label>
      {key('videoKey',t('视频密钥','Video API key'),s.video.api_key_masked)}
      <div className="grid2">
        <label>{t('视频模型','Video model')}<input name="video" defaultValue={s.video.model} required/></label>
        <label>{t('冷却秒数','Cooldown (s)')}<input name="cooldown" type="number" min="1" max="3600" required defaultValue={s.video.cooldown_sec}/></label>
      </div>
      <Button onClick={()=>action.mutate('video')}><PlugZap/>{t('测试视频引擎','Test video provider')}</Button>
      <h3>{t('备用语言模型','Fallback LLM')}</h3>
      <p className="muted">{t('清空地址会重置独立密钥并复用视频引擎配置。','A blank base resets separate credentials and uses the video provider.')}</p>
      <label>{t('独立接口地址','Independent API base')}<input name="llmBase" type="url" defaultValue={s.llm.api_base??''} onChange={e=>changeBase('llmKey',e.target.value)}/></label>
      {key('llmKey',t('独立密钥','Independent API key'),s.llm.api_key_masked)}
      <label>{t('备用模型','Fallback model')}<input name="llm" defaultValue={s.llm.model} required/></label>
      <h3>Edge TTS</h3>
      {key('tts',t('语音代理','TTS proxy'),s.tts.proxy_masked)}
    </fieldset>
    <div className="settings-footer stack" role="status">
      {action.error&&<Toast>{formatError(action.error)}</Toast>}
      {action.data&&<span className="cyan">{action.data.provider} · {action.data.latency_ms} ms</span>}
      {action.isSuccess&&action.variables==='clear'&&t('Gemini 密钥已清除','Gemini keys cleared')}
      <button className="primary" disabled={action.isPending}><Save/>{t('保存设置','Save settings')}</button>
    </div>
  </form>
}

export function SettingsModal({onClose}:{onClose:()=>void}){
  const {t,formatError}=useI18n()
  const settings=useQuery({queryKey:['settings'],queryFn:()=>api.settings(),gcTime:0})
  const enabled=useStudioStore(s=>s.publishCapabilities?.effective_enabled)
  const [selected,select]=useState<'models'|'douyin'>('models')
  const tab=enabled?selected:'models'
  const models=t('模型与连接','Models and connections')
  return <Modal title={enabled?t('设置','Settings'):models} onClose={onClose}>
    {enabled&&<Tabs<'models'|'douyin'> value={tab} onChange={select}
      items={[['models',models],['douyin',t('发布渠道 · 抖音','Publishing · Douyin')]]}/>}
    <div hidden={tab!=='models'}>
      {settings.data?<SettingsForm settings={settings.data} onClose={onClose}/>:settings.error?
        <Toast>{formatError(settings.error)}</Toast>:t('加载中…','Loading…')}
    </div>
    {enabled&&<div hidden={tab!=='douyin'}><DouyinAccountPanel/></div>}
  </Modal>
}
