import { useEffect, useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { KeyRound } from 'lucide-react'
import { api } from '../api/client'
import type { AuthDTO } from '../api/types'
import { useI18n } from '../i18n'
import { Button, Card, Toast } from '../design/primitives'

export function LocaleSwitcher(){
  const {locale,setLocale}=useI18n()
  return <div className="switcher">{(['zh-CN','en-US'] as const).map(key=>
    <Button key={key} lang={key} aria-pressed={locale===key} onClick={()=>setLocale(key)}>{key==='zh-CN'?'中文':'EN'}</Button>
  )}</div>
}

export function AuthGate({children}:{children:(auth:AuthDTO,logout:()=>void)=>ReactNode}){
  const {t,formatError}=useI18n()
  const client=useQueryClient()
  const auth=useQuery({queryKey:['auth'],queryFn:()=>api.me()})
  const [token,setToken]=useState('')
  const login=useMutation({mutationFn:()=>api.login(token),onSuccess:data=>{
    setToken('')
    client.setQueryData(['auth'],data)
  }})
  const logout=useMutation({mutationFn:()=>api.logout(),onSuccess:data=>{
    client.clear()
    client.setQueryData(['auth'],data)
  }})
  useEffect(()=>{
    const recheck=()=>{void client.invalidateQueries({queryKey:['auth']})}
    window.addEventListener('vf:unauthorized',recheck)
    return ()=>window.removeEventListener('vf:unauthorized',recheck)
  },[client])
  if(auth.data && (!auth.data.auth_required || auth.data.authenticated)){
    return <>{logout.error && <Toast>{formatError(logout.error)}</Toast>}{children(auth.data,()=>{if(!logout.isPending)logout.mutate()})}</>
  }
  return <main className="gate"><Card className="stack">
    <div className="row between"><img src="/mark.svg" width="40" alt="VisionFlow"/><LocaleSwitcher/></div>
    <h1>VisionFlow Studio</h1>
    {auth.error ? <><Toast>{formatError(auth.error)}</Toast><Button onClick={()=>auth.refetch()}>{t('重新连接','Reconnect')}</Button></> :
      auth.isPending ? <p role="status">{t('正在连接…','Connecting…')}</p> :
      <form className="stack" onSubmit={e=>{e.preventDefault();login.mutate()}}>
        <label>{t('访问口令','Access token')}<input type="password" autoComplete="current-password" value={token} required onChange={e=>setToken(e.target.value)}/></label>
        {login.error && <Toast>{formatError(login.error)}</Toast>}
        <button className="primary" disabled={login.isPending}><KeyRound/>{t('进入工作室','Enter studio')}</button>
      </form>}
  </Card></main>
}
