import { useState, type ReactNode } from 'react'
import { Download, RefreshCw } from 'lucide-react'
import type { JobPublicDTO } from '../api/types'
import { useI18n } from '../i18n'

interface Props {
  job: JobPublicDTO
  actions?: (displayed: JobPublicDTO) => ReactNode
}

export function MediaPlayer(props: Props) {
  return <PinnedPlayer key={props.job.id} {...props}/>
}

// Each output has an immutable URL. Hold its metadata, too, so that downloads
// and sequel requests always refer to exactly the revision being viewed.
function PinnedPlayer({ job, actions }: Props) {
  const { t } = useI18n()
  const [selection, setSelection] = useState<JobPublicDTO | null>(() => job.media_url ? job : null)
  if (!selection && job.media_url) setSelection(job)
  if (!selection?.media_url) return null
  return <div className="stack">
    <video controls playsInline preload="metadata"
      className="w-full rounded-xl bg-black object-contain max-h-[60vh]"
      src={selection.media_url} poster={selection.preview_url ?? undefined}
      aria-label={selection.title}/>
    <div className="row">
      <span className="badge">v{selection.media_revision}</span>
      {job.media_url && job.media_revision > selection.media_revision &&
        <button type="button" className="primary switch-revision" onClick={() => setSelection(job)}>
          <RefreshCw size={15}/>{t('切换到新版', 'Switch to latest')} · v{job.media_revision}
        </button>}
      <a className="row cyan" href={selection.media_url} download>
        <Download size={16}/>{t('下载', 'Download')}
      </a>
      {actions?.(selection)}
    </div>
  </div>
}
