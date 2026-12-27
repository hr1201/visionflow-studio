// Exercise the built SPA without connecting to an instance or a model provider.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { chromium } from 'playwright-core'
import { preview } from 'vite'

const video = execFileSync('ffmpeg', ['-v','error','-f','lavfi','-i','testsrc2=size=320x180:rate=8',
  '-t','10','-c:v','libvpx','-deadline','realtime','-f','webm','pipe:1'])
const now = '2026-12-25T08:30:00.000Z'
const defaults = {aspect_ratio:'16:9', director_preset:'auto', style_bible:'', protagonist:'', voice:'en-US-JennyNeural', locale:'en-US'}
const projects = ['cinema','screen_dub'].map((type,i) => ({
  id:'prj_'+i, type, title:i ? 'Studio walkthrough' : 'Night crossing', description:'', status:'active',
  default_settings:defaults, counts:{done_jobs:1,running_jobs:0}, created_at:now, updated_at:now,
}))
const plan = {source_url:'/api/media/ast_source',source_width:320,source_height:180,source_duration_sec:10,source_fps:8,
  context:'',voice:defaults.voice,locale:defaults.locale,show_hud:true,cuts:[],steps:[],
  privacy_items:[{id:'mask',label:'Account',action:'blur',start_sec:0,end_sec:6,x:.2,y:.3,width:.4,height:.2}]}
const jobs = projects.map(({id,title},i) => ({
  id:'job_'+i, project_id:id, title, operation:i?'screen_dub':'new_film', status:'done', stage_code:'DONE',
  progress:100, media_url:'/api/media/ast_'+i, media_revision:1, state_revision:2, actual_duration:10,
  dub_plan:i?plan:null, shot_items:[], created_at:now, updated_at:now,
  steps:(i?['upload','analyze','review','audio','render']:['plan','script','images','video','audio','render'])
    .map(node=>({node,progress:100,status:'done',detail_code:'DONE'})),
}))
const ready = {status:'ready'}
const provider_status = {gemini:ready,video:ready,llm:ready}
const reel_plan = [1,2,3,4].map(reel=>({reel,duration_sec:10,mode:reel===1?'generate':'extend'}))
const board = {
  id:'prv_1',status:'draft',created_at:now,revision:1,writer_used:'template',effective_aspect_ratio:'16:9',
  settings:{...defaults,duration_sec:40,cinema_mode:'native_extend',script:'A ferry crosses the lake.'},reel_plan,
  blueprint:{title:projects[0].title,synopsis:'A night ferry approaches the shore.',
    reels:reel_plan.map(r=>({...r,subject:'Ferry',environment:'Lake',action:'Approach',camera:'Wide',lighting:'Dusk',
      sound:'Waves',dialogue:[{speaker:'Pilot',text:'Land ahead.',start_sec:0,end_sec:3}]}))},
}
const settings = {gemini:{model:'writer',keys_masked:[],proxies_masked:[]},video:{api_base:'',model:'video',cooldown_sec:60},
  llm:{model:'fallback'},tts:{},provider_status}

async function exercise(browser, url, width, height) {
  const page = await browser.newPage({viewport:{width,height}})
  const errors = []
  page.setDefaultTimeout(5000)
  page.on('pageerror', error=>errors.push(error.message))
  page.on('console', message=>{if(message.type()==='error') errors.push(message.text())})
  await page.route('**/api/**', route=>{
    const path = new URL(route.request().url()).pathname
    if(path.startsWith('/api/media/')) return route.fulfill({body:video,contentType:'video/webm'})
    if(path==='/api/auth/me' || path==='/api/auth/logout') return route.fulfill({json:{auth_required:true,authenticated:path.endsWith('/me')}})
    if(path==='/api/settings') return route.fulfill({json:settings})
    if(path.endsWith('/storyboards')) return route.fulfill({json:{items:[board]}})
    errors.push(path)
    return route.abort()
  })
  await page.addInitScript(snapshot=>{
    window.EventSource = class extends EventTarget {
      constructor() {
        super()
        window.emit = (type,payload)=>this.dispatchEvent(new MessageEvent(type,{data:JSON.stringify(payload)}))
        queueMicrotask(()=>window.emit('snapshot',snapshot))
      }
      close() {}
    }
  }, {projects,jobs,assets:[],provider_status,server_time:now})
  let count = 0
  const click = selector=>page.locator(selector).first().click()
  async function check(name) {
    const sizes = await page.evaluate(()=>[document.documentElement, ...document.querySelectorAll('dialog[open], .work, .shown, .vf-drawer, .vf-reels, .dub-workbench, .filters, .panel, .topbar')]
      .map(el=>[el.className,el.scrollWidth,el.clientWidth]))
    for(const [el,scroll,client] of sizes) assert.ok(scroll<=client, name+' '+el+' '+scroll+' > '+client)
    assert.deepEqual(errors,[])
    if (process.env.VF_CAPTURE) await page.screenshot({path:'test-results/'+width+'-'+name+'.png'})
    count++
  }
  async function stage(index) {
    if (width<1280) {
      await click('.studio-mobile button')
      await check('stages-'+count)
    }
    await page.locator('.rail nav button').nth(index).click()
  }
  async function checkFooter(selector, fieldSelector) {
    const footer = page.locator(selector)
    async function visibleAboveDrawer() {
      const box = await footer.boundingBox()
      const drawer = await page.locator('.vf-drawer').boundingBox()
      assert.ok(box.y >= 0 && box.y + box.height <= drawer.y + 1, selector+' overlaps the job drawer')
      return box.y
    }
    assert.deepEqual(await footer.evaluate(el => {
      const css = getComputedStyle(el)
      return [css.position, css.backgroundColor, css.borderTopWidth]
    }), ['sticky', 'rgb(17, 22, 36)', '1px'])
    await visibleAboveDrawer()
    const fields = await page.locator(fieldSelector).all()
    assert.ok(fields.length, 'No fields matched '+fieldSelector)
    for (const field of fields) {
      await field.evaluate(el => el.scrollIntoView({block:'end'}))
      const box = await field.boundingBox()
      assert.ok(box.y >= 0 && box.y + box.height <= await visibleAboveDrawer(), fieldSelector+' hidden under '+selector)
    }
    await click('.vf-drawer-toggle')
    await page.waitForFunction(() => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--drawer-height')) > 48)
    await visibleAboveDrawer()
    await click('.vf-drawer-toggle')
    await page.evaluate(() => window.scrollTo(0, 0))
  }
  await page.goto(url)
  await page.waitForSelector('.tile')
  await check('projects-hub')
  await page.evaluate(()=>window.emit('snapshot',{projects:[],jobs:[],assets:[]}))
  await page.waitForSelector('.opening')
  await check('first-run')
  await page.evaluate(snapshot=>window.emit('snapshot',snapshot),{projects,jobs,assets:[],provider_status})
  await page.waitForSelector('.tile')
  await click('.heading .primary')
  await page.fill('input[name=title]','Night ferry')
  assert.ok(await page.locator('form').evaluate(form=>form.checkValidity()))
  await check('create')
  await page.keyboard.press('Escape')
  await click('.topbar > .icon')
  await page.waitForSelector('.settings')
  await check('settings')
  await page.keyboard.press('Escape')
  await click('.topbar a[href="/assets"]')
  await check('assets')
  await click('.topbar a[href="/"]')
  await click('[href="/projects/prj_0"]')
  await check('brief')
  if(width<1280) {
    await click('.studio-mobile button:last-child')
    await check('inspector')
    await click('.inspector .studio-mobile')
  }
  await stage(1)
  await check('references')
  await stage(2)
  await page.waitForSelector('.vf-reels')
  await check('cinema-storyboard')
  await checkFooter('.vf-shootbar', '.vf-reels + fieldset .grid2 textarea, .vf-cue-text textarea')
  if (width >= 1280) {
    const contrast = await page.locator('.vf-ref button:disabled').first().evaluate(button => {
      const luminance = color => color.match(/\d+/g).slice(0,3).reduce((sum, channel, i) => {
        const c = channel / 255
        return sum + [0.2126,0.7152,0.0722][i] * (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
      }, 0)
      const css = getComputedStyle(button)
      if (css.opacity !== '1') return 0
      return (luminance(getComputedStyle(button.querySelector('span')).color) + 0.05) / (luminance(css.backgroundColor) + 0.05)
    })
    assert.ok(contrast >= 5.8, 'Reference label contrast '+contrast)
  }
  await stage(3)
  await check('production')
  await stage(4)
  const player = page.locator('video')
  await player.evaluate(async el=>{el.muted=true; await el.play(); window.originalPlayer=el})
  await page.waitForFunction(()=>window.originalPlayer.currentTime>0.1)
  await page.evaluate(job=>window.emit('job.updated',{job}),{...jobs[0],state_revision:3,media_revision:2,media_url:'/api/media/ast_latest'})
  await page.waitForSelector('.switch-revision')
  await page.evaluate(snapshot=>window.emit('snapshot',snapshot),{projects,jobs:[jobs[1],{...jobs[0],state_revision:3,media_revision:2,media_url:'/api/media/ast_latest'}],assets:[],provider_status})
  await click('button[lang="en-US"]')
  await page.waitForSelector('.switch-revision')
  assert.ok(await player.evaluate(el=>el===window.originalPlayer && !el.paused && el.currentTime>0.1 && el.src.endsWith('/ast_0')))
  await check('release')
  await click('.switch-revision')
  assert.equal(await player.getAttribute('src'),'/api/media/ast_latest')
  await click('.topbar a[href="/"]')
  await check('english-workspace')
  await click('[href="/projects/prj_1"]')
  await check('upload')
  await stage(1)
  await page.waitForSelector('canvas')
  await check('dubbing-privacy-canvas')
  assert.equal(await page.locator('.dub-footer button').count(), 2)
  await checkFooter('.dub-footer', '.dub-workbench > .stack:last-child > button')
  await stage(2)
  await check('render')
  await stage(3)
  await check('dub-release')
  await click('.vf-drawer-toggle')
  await check('queue')
  await click('.topbar > .icon:last-child')
  await page.waitForSelector('.gate input[type=password]')
  await check('login')
  console.log(width+'x'+height, count+' views passed, no overflow or browser errors, playback preserved')
  await page.close()
}

const server = await preview({preview:{host:'127.0.0.1',port:0,open:false}})
try {
  const browser = await chromium.launch({channel:process.env.VF_BROWSER || 'chrome'})
  try {
    for (const [width,height] of [[1920,992],[390,844]]) await exercise(browser, server.resolvedUrls.local[0], width, height)
  } finally { await browser.close() }
} finally { await server.close() }
