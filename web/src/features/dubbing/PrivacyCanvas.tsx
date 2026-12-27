import { useCallback, useEffect, useRef, useState, type PointerEvent } from 'react'
import { Pause, Play, Volume2, VolumeX } from 'lucide-react'
import type { DubPlan, PrivacyItem } from '../../api/types'
import { useI18n } from '../../i18n'

type Point = { x: number, y: number }
export type Box = Point & { width: number, height: number }

function pointer(event: PointerEvent<HTMLCanvasElement>): Point {
  const rect = event.currentTarget.getBoundingClientRect()
  const clamp = (n: number) => Math.max(0, Math.min(1, n))
  return { x: clamp((event.clientX - rect.left) / rect.width), y: clamp((event.clientY - rect.top) / rect.height) }
}

function rectangle(start: Point, end: Point): Box {
  return {
    x: Math.min(start.x, end.x), y: Math.min(start.y, end.y),
    width: Math.abs(end.x - start.x), height: Math.abs(end.y - start.y),
  }
}

export function timecode(sec: number) {
  const ticks = Math.floor(sec * 100)
  const pair = (n: number) => String(n).padStart(2, '0')
  return pair(Math.floor(ticks / 6000)) + ':' + pair(Math.floor(ticks / 100) % 60) + '.' + pair(ticks % 100)
}

type Props = {
  plan: DubPlan
  selected: string
  onSelect: (item: PrivacyItem) => void
  onDraw: (box: Box, time: number) => void
  seek?: { time: number }
}

export function PrivacyCanvas({ plan, selected, onSelect, onDraw, seek }: Props) {
  const { t } = useI18n()
  const [source] = useState(plan.source_url)
  const video = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const [time, setTime] = useState(0)
  const [failed, setFailed] = useState(false)
  const drag = useRef<{ id: number, origin: Point } | null>(null)
  const preview = useRef<Box | null>(null)
  const duration = plan.source_duration_sec
  const ratio = plan.source_width / plan.source_height

  const paint = useCallback(() => {
    const el = canvas.current
    const ctx = el?.getContext('2d')
    if (!ctx || !el) return
    const seconds = video.current?.currentTime ?? 0
    const stroke = Math.max(1, el.width / 450)
    ctx.clearRect(0, 0, el.width, el.height)
    function draw({ x, y, width, height }: Box, color: string) {
      if (!ctx || !el) return
      ctx.lineWidth = stroke
      ctx.fillStyle = color + '25'
      ctx.strokeStyle = color
      ctx.fillRect(x * el.width, y * el.height, width * el.width, height * el.height)
      ctx.strokeRect(x * el.width, y * el.height, width * el.width, height * el.height)
    }
    for (const item of plan.privacy_items) {
      if (item.start_sec <= seconds && seconds < item.end_sec && item.action !== 'ignore') {
        draw(item, item.id === selected ? '#fbbf24' : '#fb4060')
      }
    }
    if (preview.current) draw(preview.current, '#22d3ee')
  }, [plan.privacy_items, selected])

  useEffect(() => {
    paint()
    if (!playing) return
    let frame: number
    function tick() {
      paint()
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, paint])

  function jump(seconds: number) {
    if (video.current && Number.isFinite(seconds)) {
      video.current.currentTime = Math.max(0, Math.min(duration, seconds))
      setTime(video.current.currentTime)
    }
  }
  useEffect(() => {
    if (seek) {
      if (video.current && !video.current.paused) video.current.pause()
      jump(seek.time)
    }
  }, [seek])

  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (!drag.current || drag.current.id !== event.pointerId) return
    const point = pointer(event)
    const box = rectangle(drag.current.origin, point)
    drag.current = null
    preview.current = null
    paint()
    const now = video.current?.currentTime ?? 0
    if (box.width * plan.source_width >= 1 && box.height * plan.source_height >= 1) {
      onDraw(box, now)
      return
    }
    const hit = plan.privacy_items.find(item => item.action !== 'ignore' && item.start_sec <= now && now < item.end_sec &&
      item.x <= point.x && point.x <= item.x + item.width && item.y <= point.y && point.y <= item.y + item.height)
    if (hit) onSelect(hit)
  }
  return <div className="dub-preview">
    <div className="dub-frame" style={{ aspectRatio: ratio, maxWidth: ratio * 54 + 'dvh' }}>
      <video src={source} ref={video} playsInline muted={muted} preload="auto"
        onError={() => setFailed(true)} onPlaying={() => setPlaying(true)} onPause={() => setPlaying(false)}
        onTimeUpdate={e => setTime(e.currentTarget.currentTime)} onSeeked={paint} onLoadedData={paint} />
      <canvas aria-label={t('绘制隐私框', 'Draw privacy boxes')} ref={canvas}
        width={Math.min(1920, Math.round(1080 * ratio))} height={Math.min(1080, Math.round(1920 / ratio))}
        onPointerDown={event => {
          if (drag.current || event.button !== 0) return
          event.currentTarget.setPointerCapture?.(event.pointerId)
          if (video.current && !video.current.paused) video.current.pause()
          drag.current = { id: event.pointerId, origin: pointer(event) }
        }}
        onPointerMove={event => {
          if (drag.current && drag.current.id === event.pointerId) {
            preview.current = rectangle(drag.current.origin, pointer(event))
            paint()
          }
        }}
        onPointerUp={finish} onLostPointerCapture={() => { drag.current = null; preview.current = null; paint() }}
        onPointerCancel={() => { drag.current = null; preview.current = null; paint() }} />
    </div>
    <div className="dub-controls">
      <button type="button" className="icon" aria-label={playing ? t('暂停', 'Pause') : t('播放', 'Play')} onClick={() => {
        if (playing) video.current?.pause()
        else video.current?.play().catch(() => setFailed(true))
      }}>{playing ? <Pause /> : <Play />}</button>
      <input type="range" min={0} max={duration} step="any" value={time}
        aria-label={t('定位时间', 'Seek')} onChange={event => jump(Number(event.target.value))} />
      <small>{timecode(time)} / {timecode(duration)}</small>
      <button type="button" className="icon" aria-label={muted ? t('取消静音', 'Unmute') : t('静音', 'Mute')} onClick={() => setMuted(!muted)}>
        {muted ? <VolumeX /> : <Volume2 />}
      </button>
    </div>
    {failed && <p role="alert">{t('无法播放原片，请检查媒体格式或登录状态。', 'Cannot play source. Check the recording format or sign-in status.')}</p>}
    <small className="muted">{plan.source_width} × {plan.source_height} · {plan.source_fps.toFixed(2)} fps</small>
  </div>
}

