export type YogacoHud = {
  /** false se la sessione non è stata avviata da yogaco: la mod non disegna nulla */
  active: boolean
  model: string
  /** stato del server: idle, prefill, decode, offline */
  phase: 'idle' | 'prefill' | 'decode' | 'offline'
  /** decode in corso, tok/s (stimato dai token generati tra due letture) */
  liveDecode: number | null
  /** ultima richiesta conclusa, dai contatori di /metrics */
  lastPrefill: number | null
  lastDecode: number | null
  lastPromptTokens: number | null
  lastMtp: number | null
  /** token nella slot del server e sua finestra */
  serverTokens: number | null
  serverCtx: number | null
}

declare module 'claude-code' {
  interface PluginState {
    'yogaco-hud': { hud: YogacoHud }
  }
}
