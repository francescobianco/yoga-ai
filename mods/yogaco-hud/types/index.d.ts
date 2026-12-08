export type YogacoHud = {
  /** false if the session was not started by yogaco: the mod draws nothing */
  active: boolean
  model: string
  /** server state: idle, prefill, decode, offline */
  phase: 'idle' | 'prefill' | 'decode' | 'offline'
  /** decode in progress, tok/s (estimated from tokens generated between two reads) */
  liveDecode: number | null
  /** last finished request, from the /metrics counters */
  lastPrefill: number | null
  lastDecode: number | null
  lastPromptTokens: number | null
  lastMtp: number | null
  /** tokens in the server slot and its window */
  serverTokens: number | null
  serverCtx: number | null
}

declare module 'claude-code' {
  interface PluginState {
    'yogaco-hud': { hud: YogacoHud }
  }
}
