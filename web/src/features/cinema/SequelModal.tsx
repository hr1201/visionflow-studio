import { useState, type FormEvent } from 'react'
import { Clapperboard } from 'lucide-react'
import type { JobPublicDTO } from '../../api/types'
import { api } from '../../api/client'
import { Modal } from '../../design/primitives'
import { useI18n } from '../../i18n'

interface Props {
  parent: JobPublicDTO
  onClose: () => void
  onAccepted: (jobId: string) => void
}

export function SequelModal({ parent, onClose, onAccepted }: Props) {
  const { t, formatError } = useI18n()
  const [title, setTitle] = useState(parent.title + t(' · 续篇', ' · Sequel'))
  const [script, setScript] = useState('')
  const [duration, setDuration] = useState('10')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<unknown>()

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!parent.can_extend || pending || !title.trim() || !script.trim()) return
    setPending(true)
    setError(undefined)
    try {
      const result = await api.sequel(parent.id, {
        parent_revision: parent.media_revision,
        title, script, extension_duration: Number(duration),
      })
      onAccepted(result.job_ids[0])
    } catch (err) {
      setError(err)
    } finally {
      setPending(false)
    }
  }

  return <Modal title={t('续拍下一幕', 'Shoot a sequel')} onClose={() => !pending && onClose()}>
    <form className="stack" onSubmit={submit}>
      <div className="row">
        <span className="badge">@Video1 · v{parent.media_revision}</span>
        {parent.title} · {t('片尾 5 秒', 'Final 5 seconds')}
      </div>
      <video className="w-full rounded-xl bg-black max-h-[30vh]" playsInline controls
        src={parent.media_url ?? undefined}
        onLoadedMetadata={({currentTarget:v}) => {
          if (Number.isFinite(v.duration)) v.currentTime = Math.max(0, v.duration - 5)
        }}/>
      <label>{t('续篇片名', 'Sequel title')}
        <input required value={title} onChange={e => setTitle(e.target.value)}/>
      </label>
      <label>{t('下一幕剧本', 'Next scene')}
        <textarea rows={4} required value={script} onChange={e => setScript(e.target.value)}/>
      </label>
      <label>{t('新增时长（4–30 秒）', 'Added duration (4–30 s)')}
        <input type="number" required min={4} max={30} step={1}
          value={duration} onChange={e => setDuration(e.target.value)}/>
      </label>
      <small className="amber">{t('沿用母片画幅与参考图。本次续拍将调用视频服务。', 'Inherits the parent framing and references. This submits new video generation.')}</small>
      {error != null && <div role="alert">{formatError(error)}</div>}
      <button className="primary" disabled={pending || !title.trim() || !script.trim() || !parent.can_extend}>
        <Clapperboard size={16}/>{t('确认续拍', 'Confirm sequel')}
      </button>
    </form>
  </Modal>
}
