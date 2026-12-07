import { atom, read, update } from 'claude-code'
import type { EngineInterface, Register } from 'claude-code'

type E = EngineInterface

import type { YogacoHud } from '../types'

// yogaco-hud: una riga sopra il prompt che dice che questa è una sessione yogaco
// (Claude Code sul modello locale di yoga-ai) e mostra la velocità del server
// llama.cpp e lo stato del contesto.
//
// Gira solo dove yogaco l'ha caricata (--plugin-dir) e, per sicurezza, solo se
// l'ambiente ha YOGACO=1: altrove non disegna e non interroga nulla.

const initial: YogacoHud = {
  active: false,
  model: '',
  phase: 'offline',
  liveDecode: null,
  lastPrefill: null,
  lastDecode: null,
  lastPromptTokens: null,
  lastMtp: null,
  serverTokens: null,
  serverCtx: null,
}

const hud = atom({ plugin: 'yogaco-hud', key: 'hud' } as const, initial)

type Metrics = Record<string, number>

function parseMetrics(text: string): Metrics {
  const out: Metrics = {}
  for (const line of text.split('\n')) {
    const m = /^llamacpp:([a-z_]+)\s+([0-9.eE+-]+)/.exec(line)
    if (m && m[1] !== undefined) out[m[1]] = Number(m[2])
  }
  return out
}

type Slot = {
  n_ctx?: number
  is_processing?: boolean
  n_prompt_tokens?: number
  next_token?: { n_decoded?: number }[]
}

function fmtK(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`
}

function fmtRate(n: number | null): string {
  if (n === null || !isFinite(n)) return '–'
  return n >= 100 ? n.toFixed(0) : n.toFixed(1)
}

function bar(percent: number, width = 10): string {
  const full = Math.max(0, Math.min(width, Math.round((percent / 100) * width)))
  return '▰'.repeat(full) + '▱'.repeat(width - full)
}

// stato del modulo (riparte a ogni reload, come i timer)
let url = 'http://127.0.0.1:8080'
let polling = false
let prevMetrics: Metrics | null = null
let lastDecoded = 0
let lastAt = 0
let wasProcessing = false

async function getJson<T>($: E, path: string): Promise<T | null> {
  try {
    const r = await $.http.fetch(url + path, { timeoutMs: 2000 })
    return r.ok ? (JSON.parse(r.text) as T) : null
  } catch {
    return null
  }
}

async function getMetrics($: E): Promise<Metrics | null> {
  try {
    const r = await $.http.fetch(url + '/metrics', { timeoutMs: 2000 })
    return r.ok ? parseMetrics(r.text) : null
  } catch {
    return null
  }
}

// velocità dell'ultima richiesta conclusa, dalla differenza dei contatori
async function closeRequest($: E) {
  const m = await getMetrics($)
  if (!m) return
  const p = prevMetrics
  prevMetrics = m
  if (!p) return
  const dPromptTok = (m.prompt_tokens_total ?? 0) - (p.prompt_tokens_total ?? 0)
  const dPromptSec = (m.prompt_seconds_total ?? 0) - (p.prompt_seconds_total ?? 0)
  const dGenTok = (m.tokens_predicted_total ?? 0) - (p.tokens_predicted_total ?? 0)
  const dGenSec = (m.tokens_predicted_seconds_total ?? 0) - (p.tokens_predicted_seconds_total ?? 0)
  const dDraft = (m.spec_decode_num_draft_tokens_total ?? 0) - (p.spec_decode_num_draft_tokens_total ?? 0)
  const dAcc = (m.spec_decode_num_accepted_tokens_total ?? 0) - (p.spec_decode_num_accepted_tokens_total ?? 0)
  await update($, hud, st => ({
    ...st,
    lastPrefill: dPromptTok > 0 && dPromptSec > 0 ? dPromptTok / dPromptSec : st.lastPrefill,
    lastPromptTokens: dPromptTok > 0 ? dPromptTok : st.lastPromptTokens,
    lastDecode: dGenTok > 1 && dGenSec > 0 ? dGenTok / dGenSec : st.lastDecode,
    lastMtp: dDraft > 0 ? dAcc / dDraft : st.lastMtp,
  }))
}

async function poll($: E) {
  if (polling) return
  polling = true
  try {
    const slots = await getJson<Slot[]>($, '/slots')
    if (!slots || slots.length === 0) {
      await update($, hud, (st): YogacoHud => (st.phase === 'offline' ? st : { ...st, phase: 'offline', liveDecode: null }))
      wasProcessing = false
      return
    }
    const s: Slot = slots[0] ?? {}
    const decoded = s.next_token?.[0]?.n_decoded ?? 0
    const now = await $.clock.now()
    const processing = !!s.is_processing
    let live: number | null = null
    if (processing && decoded > 0 && decoded >= lastDecoded && now > lastAt) {
      const rate = ((decoded - lastDecoded) * 1000) / (now - lastAt)
      live = decoded > lastDecoded ? rate : null
    }
    lastDecoded = processing ? decoded : 0
    lastAt = now
    const phase: YogacoHud['phase'] = !processing ? 'idle' : decoded === 0 ? 'prefill' : 'decode'
    const tokens = (s.n_prompt_tokens ?? 0) + (processing ? decoded : 0)
    await update($, hud, st => ({
      ...st,
      phase,
      liveDecode: phase === 'decode' ? (live ?? st.liveDecode) : null,
      serverTokens: tokens > 0 ? tokens : st.serverTokens,
      serverCtx: s.n_ctx ?? st.serverCtx,
    }))
    if (wasProcessing && !processing) await closeRequest($)
    wasProcessing = processing
  } finally {
    polling = false
  }
}


export const register: Register = on => {
  on('session.start', async ($, e, next) => {
    if ((await $.env.get('YOGACO')) !== '1') {
      return next(e)
    }
    url = ((await $.env.get('ANTHROPIC_BASE_URL')) ?? url).replace(/\/+$/, '')
    const model = (await $.env.get('ANTHROPIC_MODEL')) ?? 'modello locale'
    await update($, hud, st => ({ ...st, active: true, model }))
    prevMetrics = await getMetrics($)
    $.clock.every(1000, () => {
      void poll($)
    })
    return next(e)
  })

  on('ui.render', { component: 'AbovePrompt' }, async ($, e, next) => {
    const st = await read($, hud)
    if (!st.active) {
      return next(e)
    }
    const { Box, Text } = $.ui.resolve(e)

    // contesto: quello che Claude Code ha mandato all'ultima risposta, contro la
    // finestra vera del server (CLAUDE_CODE_MAX_CONTEXT_TOKENS impostato da yogaco)
    const { context } = await $.session.usage()
    const window = st.serverCtx ?? context.window
    const used = context.tokens ?? st.serverTokens
    const percent = used !== null && used !== undefined && window ? Math.round((used / window) * 100) : null
    const ctxColor = percent === null ? 'subtle' : percent >= 85 ? 'error' : percent >= 65 ? 'warning' : 'success'

    let state: string
    let stateColor = 'subtle'
    if (st.phase === 'offline') {
      state = 'server spento'
      stateColor = 'error'
    } else if (st.phase === 'prefill') {
      state = '⏵ prefill…'
      stateColor = 'warning'
    } else if (st.phase === 'decode') {
      state = `✎ ${fmtRate(st.liveDecode)} tok/s`
      stateColor = 'claude'
    } else {
      state = 'pronto'
    }

    const last: string[] = []
    if (st.lastDecode !== null) last.push(`decode ${fmtRate(st.lastDecode)} tok/s`)
    if (st.lastPrefill !== null) last.push(`prefill ${fmtRate(st.lastPrefill)} tok/s` + (st.lastPromptTokens ? ` (${fmtK(st.lastPromptTokens)})` : ''))
    if (st.lastMtp !== null) last.push(`MTP ${Math.round(st.lastMtp * 100)}%`)

    return (
      <Box>
        <Text color="claude" weight="bold">yogaco</Text>
        <Text dimColor> · {st.model} · </Text>
        <Text color={stateColor}>{state}</Text>
        {last.length > 0 ? <Text dimColor> │ ultima: {last.join(' · ')}</Text> : null}
        <Text dimColor> │ contesto </Text>
        <Text color={ctxColor}>
          {percent === null ? `– / ${fmtK(window)}` : `${fmtK(used as number)} / ${fmtK(window)} ${bar(percent)} ${percent}%`}
        </Text>
      </Box>
    )
  })
}
