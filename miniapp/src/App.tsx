import { useCallback, useEffect, useRef, useState } from 'react'

declare global { interface Window { Telegram?: { WebApp?: { initData: string; platform?: string; ready(): void; expand(): void; sendData(data: string): void; themeParams?: Record<string, string>; colorScheme?: string; onEvent(event: string, handler: () => void): void; offEvent(event: string, handler: () => void): void } } } }
type Position = { n: number; title: string; meaning: string }
type Spread = { id: string; name_ru?: string; name?: string; category: string; cards: number; when?: string; description?: string; layout: string; positions: Position[]; tips?: string[]; selectable?: boolean; clarifier?: boolean; timeframe?: string }
type Card = { id: string; name_ru: string; name_en: string; aliases_ru: string[] }
type RequestRow = { id: number; status: string; question: string; spread_name?: string; spread?: Spread; draws?: { position_n: number; card_id: string; reversed: boolean }[]; client_name?: string; client_username?: string | null; client_telegram_id?: number | null; client_blocked?: boolean; failure_reason?: string; sensitive_flag?: boolean; sensitive_reviewed?: boolean }
type FlagDetail = { severity: 'blocker' | 'review' | 'info'; code: string; where: string; detail: string; message: string }
type EditTag = 'meaning_error' | 'causal_overreach' | 'position_mismatch' | 'tone' | 'categorical_claim'
type Draft = { id: number; version: number; status?: string; text: string; flags: string[]; flag_details?: FlagDetail[]; edit_tags?: EditTag[]; structured?: { positions?: { position_id: string; interpretation: string }[]; synthesis?: string; advice?: string }; facts?: { positions?: { position_id: string; position_title: string }[] }; diagnostic_trace?: Record<string, unknown> }
type RuntimeSettings = { default_deck: string; auto_send: boolean; critic_enabled: boolean; ollama_chat_model: string; temperature: number; max_interpretation_chars: number; max_interpretation_tokens: number; max_spread_positions: number; enable_reversals: boolean; signature: string }
type LabDraw = { card_id: string; reversed: boolean }
type ParsedCard = { position_n: number; card_id: string; card_name: string; reversed: boolean }
type EditStat = { request_id: number; version: number; draft_length: number; final_length: number; similarity: number; edited_positions?: number; total_positions?: number; edited_position_share?: number | null; sent_at: string; edit_tags?: EditTag[] }
type RewriteTag = 'categorical_claim' | 'position_mismatch' | 'meaning_error' | 'causal_overreach'
type RewriteProposal = { field: string; tag: RewriteTag; before: string; proposed: string }
type LabResult = { text: string; story_report: string; model: string; flags: string[]; calls: number; elapsed_ms: number; structured: { positions: { position_id: string; position_fit: 'fit' | 'tension' | 'unclear' }[] }; facts: { positions: { position_id: string; position_title: string; card_name: string }[]; counts: { major_arcana: number; reversed: number; suits: Record<string, number>; pip_numbers: Record<string, number>; strong_repeated_number_motifs: Record<string, number> } } }
type MemoryState = { enabled: boolean; items: { date: string; spread: string; topic: string; cards: { card_id: string; card_name: string; orientation: 'upright' | 'reversed' }[]; feedback: string }[] }
const memoryFeedbackNames: Record<string, string> = { matched: 'совпало', partially: 'частично совпало', not_matched: 'не совпало', not_provided: 'не оценено' }

const configuredApi = import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
const localAdminMode = ['127.0.0.1', 'localhost', '::1'].includes(window.location.hostname)
const API = configuredApi
  ? `${configuredApi}/api`
  : window.location.hostname.endsWith('github.io')
    ? 'http://127.0.0.1:8000/api'
    : '/api'
const statusNames: Record<string, string> = { new: 'Новая', spread_pending: 'Подбираем схему', spread_ready: 'Схема готова', cards_pending: 'Ожидаем карты', interpreting: 'Готовим трактовку', draft_ready: 'Черновик готов', sent: 'Отправлено', rejected: 'Отклонено', failed: 'Ошибка', sensitive_review: 'Личное внимание ведущего' }

export default function App() {
  const tg = window.Telegram?.WebApp
  const [tab, setTab] = useState<'new' | 'mine' | 'memory' | 'admin' | 'lab'>(window.location.pathname.endsWith('/admin.html') || localAdminMode ? 'admin' : 'new')
  const [mode, setMode] = useState<'question' | 'spread'>('question')
  const [question, setQuestion] = useState('')
  const [topic, setTopic] = useState('')
  const [catalog, setCatalog] = useState<{ cards: Card[]; spreads: Spread[]; clarifier?: { title: string; meaning: string } }>({ cards: [], spreads: [] })
  const [requests, setRequests] = useState<RequestRow[]>([])
  const [adminRows, setAdminRows] = useState<RequestRow[]>([])
  const [selectedSpread, setSelectedSpread] = useState('three_ppf')
  const [selected, setSelected] = useState<RequestRow | null>(null)
  const selectedRequestId = useRef<number | null>(null)
  const [positions, setPositions] = useState<Position[]>([])
  const [spreadName, setSpreadName] = useState('')
  const [spreadDescription, setSpreadDescription] = useState('')
  const [spreadLayout, setSpreadLayout] = useState('')
  const [clarifierEnabled, setClarifierEnabled] = useState(false)
  const [spreadDirty, setSpreadDirty] = useState(false)
  const [forceSpreadReset, setForceSpreadReset] = useState(false)
  const [preserveDrawsOnSave, setPreserveDrawsOnSave] = useState(false)
  const [spreadAction, setSpreadAction] = useState('')
  const [draws, setDraws] = useState<Record<number, { card_id: string; reversed: boolean }>>({})
  const [pasteInput, setPasteInput] = useState('')
  const [pastePreview, setPastePreview] = useState<ParsedCard[]>([])
  const [pasteErrors, setPasteErrors] = useState<string[]>([])
  const [editStats, setEditStats] = useState<EditStat[]>([])
  const [cardSearch, setCardSearch] = useState<Record<number, string>>({})
  const [queueSearch, setQueueSearch] = useState('')
  const [draft, setDraft] = useState<Draft | null>(null)
  const [editTags, setEditTags] = useState<EditTag[]>([])
  const [rewriteField, setRewriteField] = useState('')
  const [rewriteTag, setRewriteTag] = useState<RewriteTag>('categorical_claim')
  const [rewriteProposal, setRewriteProposal] = useState<RewriteProposal | null>(null)
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [isAdmin, setIsAdmin] = useState(false)
  const [labAvailable, setLabAvailable] = useState(false)
  const [statusFilter, setStatusFilter] = useState('all')
  const [regenerateHint, setRegenerateHint] = useState('')
  const [labQuestion, setLabQuestion] = useState('')
  const [labDraws, setLabDraws] = useState<Record<number, LabDraw>>({
    1: { card_id: 'quills_09', reversed: false },
    2: { card_id: 'coins_lord', reversed: false },
    3: { card_id: 'teacups_09', reversed: false },
    4: { card_id: 'teacups_lady', reversed: false },
    5: { card_id: 'candles_02', reversed: false },
    6: { card_id: 'coins_01', reversed: true },
  })
  const [comparisonReference, setComparisonReference] = useState('')
  const [labResult, setLabResult] = useState<LabResult | null>(null)
  const [memory, setMemory] = useState<MemoryState>({ enabled: true, items: [] })
  const [runtimeSettings, setRuntimeSettings] = useState<RuntimeSettings>({ default_deck: 'jane_austen', auto_send: false, critic_enabled: false, ollama_chat_model: 'qwen3.5:9b', temperature: 0.35, max_interpretation_chars: 2500, max_interpretation_tokens: 3072, max_spread_positions: 14, enable_reversals: false, signature: 'Расклад — повод для размышления, а не прогноз' })
  const initData = tg?.initData ?? ''
  const tgPlatform = tg?.platform

  const api = useCallback(async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
    let response: Response
    try {
      response = await fetch(`${API}${path}`, { ...init, headers: { 'Content-Type': 'application/json', ...(initData ? { 'X-Telegram-Init-Data': initData } : {}), ...(localAdminMode ? { 'X-Local-Admin': '1' } : {}), ...init.headers } })
    } catch {
      const mobile = ['ios', 'android'].includes(tgPlatform ?? '')
      throw new Error(mobile && API.includes('127.0.0.1')
        ? 'Для доступа с телефона ещё не настроено приватное соединение с MacBook. Подключите оба устройства к Tailscale и используйте приватный HTTPS-адрес backend.'
        : `Не удалось связаться с локальным API (${API}). Откройте приложение в Telegram Desktop на том же MacBook, где запущен backend. Если это уже так, проверьте соединение с 127.0.0.1:8000 и разрешение локальных сетевых запросов для Telegram Desktop.`)
    }
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Ошибка ${response.status}`)
    return response.status === 204 ? undefined as T : response.json()
  }, [initData, tgPlatform])
  async function refreshMine() { setRequests(await api<RequestRow[]>('/requests')) }
  async function refreshMemory() { setMemory(await api<MemoryState>('/me/memory')) }
  async function toggleMemory() {
    const updated = await api<MemoryState>('/me/memory', { method: 'PUT', body: JSON.stringify({ enabled: !memory.enabled }) })
    setMemory(updated)
    setNotice(updated.enabled
      ? 'Память включена. Будущие расклады будут постепенно добавляться в неё.'
      : 'Память отключена. Накопленные записи сохранены, но больше не передаются модели.')
  }
  async function clearMemory() {
    if (!window.confirm('Очистить сохранённую историю персонализации? Сами заявки и трактовки останутся в истории.')) return
    const updated = await api<MemoryState>('/me/memory', { method: 'DELETE' })
    setMemory(updated)
    setNotice('История персонализации очищена. Старые расклады больше не будут использоваться моделью.')
  }
  async function refreshAdmin() {
    const [rows, settings] = await Promise.all([api<RequestRow[]>('/admin/requests'), api<RuntimeSettings>('/admin/settings')])
    setAdminRows(rows); setRuntimeSettings(settings); setIsAdmin(true)
  }
  async function toggleClientBlock() {
    if (!selected?.client_telegram_id) return
    const action = selected.client_blocked ? 'unblock' : 'block'
    await api(`/admin/users/${selected.client_telegram_id}/${action}`, { method: 'POST' })
    await refreshAdmin()
    setSelected(old => old ? { ...old, client_blocked: !old.client_blocked } : old)
    setNotice(selected.client_blocked ? 'Доступ клиента восстановлен.' : 'Клиент заблокирован и больше не сможет подавать заявки.')
  }
  useEffect(() => {
    if (tab !== 'admin' || !isAdmin) return
    let cancelled = false
    let inFlight = false
    const poll = async () => {
      if (cancelled || inFlight || busy) return
      inFlight = true
      try {
        const rows = await api<RequestRow[]>('/admin/requests')
        if (cancelled) return
        setAdminRows(rows)
        const current = selected ? rows.find(row => row.id === selected.id) : undefined
        if (current) setSelected(old => old && old.id === current.id && old.status !== current.status ? { ...old, ...current } : old)
        if (current?.status === 'draft_ready' && !draft) {
          const item = await api<Draft>(`/admin/requests/${current.id}/interpretation`)
          if (!cancelled && selectedRequestId.current === current.id) setDraft(item)
        }
      } catch {
        // Temporary polling failures must not erase the current screen or draft.
      } finally {
        inFlight = false
      }
    }
    const timer = window.setInterval(() => { void poll() }, 4000)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [tab, isAdmin, selected, draft, busy, api])

  const selectedId = selected?.id
  useEffect(() => {
    if (!selectedId) return
    try {
      sessionStorage.setItem(`admin-draws-${selectedId}`, JSON.stringify(draws))
    } catch {
      // The server copy remains authoritative when session storage is unavailable.
    }
  }, [selectedId, draws])

  useEffect(() => {
    tg?.ready(); tg?.expand()
    const applyTheme = () => {
      const params = tg?.themeParams
      if (params) Object.entries(params).forEach(([key, value]) => document.documentElement.style.setProperty(`--tg-theme-${key.replaceAll('_', '-')}`, value))
    }
    applyTheme()
    tg?.onEvent('themeChanged', applyTheme)
    let cancelled = false
    const initialize = async () => {
      const [catalogResult, mineResult, adminResult, settingsResult] = await Promise.allSettled([
        api<{ cards: Card[]; spreads: Spread[]; clarifier?: { title: string; meaning: string } }>('/catalog?deck=jane_austen'),
        api<RequestRow[]>('/requests'),
        api<RequestRow[]>('/admin/requests'),
        api<RuntimeSettings>('/admin/settings'),
      ])
      if (catalogResult.status === 'fulfilled') {
        setCatalog(catalogResult.value)
        setSelectedSpread(catalogResult.value.spreads.find(item => item.selectable !== false && item.positions?.length)?.id ?? '')
      }
      if (cancelled) return
      if (mineResult.status === 'fulfilled') setRequests(mineResult.value)
      if (adminResult.status === 'fulfilled' && settingsResult.status === 'fulfilled') {
        setAdminRows(adminResult.value); setRuntimeSettings(settingsResult.value); setIsAdmin(true)
        const requestParam = new URLSearchParams(window.location.search).get('request')
        const target = requestParam ? adminResult.value.find(row => row.id === Number(requestParam)) : undefined
        if (target) { setTab('admin'); void openAdmin(target) }
      } else {
        if (window.location.pathname.endsWith('/admin.html')) {
          const failure = adminResult.status === 'rejected' ? adminResult.reason : settingsResult.status === 'rejected' ? settingsResult.reason : null
          setNotice(failure instanceof Error ? failure.message : 'Не удалось проверить права администратора. Откройте панель из Telegram Desktop.')
        }
        const labResult = await api<{ available: boolean }>('/lab/available').catch(() => ({ available: false }))
        if (!cancelled && labResult.available) setLabAvailable(true)
      }
      const failed = [catalogResult, ...(localAdminMode ? [] : [mineResult])].find(result => result.status === 'rejected')
      if (failed?.status === 'rejected') setNotice(failed.reason instanceof Error ? failed.reason.message : 'Не удалось загрузить данные')
    }
    void initialize()
    return () => { cancelled = true; tg?.offEvent('themeChanged', applyTheme) }
    // Initial Telegram session and API bootstrap are read once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const chosenSpread = catalog.spreads.find(s => s.id === selectedSpread)
  const adminPositions = clarifierEnabled && catalog.clarifier
    ? [...positions, { n: positions.length + 1, title: catalog.clarifier.title, meaning: catalog.clarifier.meaning }]
    : positions
  const cardsComplete = adminPositions.length > 0
    && adminPositions.every(position => Boolean(draws[position.n]?.card_id))
    && new Set(adminPositions.map(position => draws[position.n]?.card_id).filter(Boolean)).size === adminPositions.length
  const cardsEditable = ['spread_ready', 'cards_pending', 'draft_ready'].includes(selected?.status ?? '')
  const cardsSaved = cardsComplete && !spreadDirty && adminPositions.every(position => {
    const saved = selected?.draws?.find(draw => draw.position_n === position.n)
    const current = draws[position.n]
    return Boolean(saved && current && saved.card_id === current.card_id && saved.reversed === current.reversed)
  })
  const filterCards = useCallback((positionN: number) => {
    const query = (cardSearch[positionN] ?? '').trim().toLocaleLowerCase('ru')
    if (!query) return catalog.cards
    const matches = catalog.cards.filter(card =>
      [card.name_ru, card.name_en, ...card.aliases_ru]
        .join(' ')
        .toLocaleLowerCase('ru')
        .includes(query),
    )
    const selectedId = draws[positionN]?.card_id
    const selectedCard = catalog.cards.find(card => card.id === selectedId)
    return selectedCard && !matches.some(card => card.id === selectedCard.id)
      ? [selectedCard, ...matches]
      : matches
  }, [catalog.cards, cardSearch, draws])

  async function submitRequest() {
    setBusy(true); setNotice('')
    try {
      const result = await api<{ id: number; status: string; requires_attention: boolean }>('/requests', { method: 'POST', body: JSON.stringify({ question: mode === 'question' ? question : '', topic: topic || null, spread_id: mode === 'spread' ? selectedSpread : null, deck: 'jane_austen' }) })
      setNotice(result.requires_attention ? 'Ваш вопрос передан ведущему лично. Автоматическая трактовка не создаётся.' : `Заявка №${result.id} принята.`)
      setQuestion(''); await refreshMine(); setTab('mine')
    } catch (e) { setNotice((e as Error).message) } finally { setBusy(false) }
  }
  async function openAdmin(row: RequestRow) {
    selectedRequestId.current = row.id
    let restoredDraws: Record<number, { card_id: string; reversed: boolean }> = Object.fromEntries((row.draws ?? []).map(item => [item.position_n, { card_id: item.card_id, reversed: item.reversed }]))
    try {
      const localDraft = sessionStorage.getItem(`admin-draws-${row.id}`)
      if (localDraft) restoredDraws = { ...restoredDraws, ...JSON.parse(localDraft) as Record<number, { card_id: string; reversed: boolean }> }
    } catch { /* Ignore malformed local draft and use server-saved cards. */ }
    setSelected(row); setPositions(row.spread?.positions ?? []); setSpreadName(row.spread?.name_ru ?? row.spread?.name ?? ''); setSpreadDescription(row.spread?.when ?? row.spread?.description ?? ''); setSpreadLayout(row.spread?.layout ?? ''); setClarifierEnabled(Boolean(row.spread?.clarifier)); setSpreadDirty(false); setForceSpreadReset(false); setPreserveDrawsOnSave(false); setDraws(restoredDraws); setDraft(null); setEditTags([]); setRewriteField(''); setRewriteProposal(null); setCardSearch({}); setRegenerateHint('')
    if (['draft_ready', 'sent'].includes(row.status)) {
      try { const item = await api<Draft>(`/admin/requests/${row.id}/interpretation`); if (selectedRequestId.current === row.id) { setDraft(item); setEditTags(item.edit_tags ?? []); setRewriteField(item.structured?.positions?.[0]?.position_id ? `position_${item.structured.positions[0].position_id}` : 'synthesis') } } catch { /* no draft yet */ }
    }
  }
  async function saveSpread() {
    if (!selected) return
    const savedSpread: Spread = { ...selected.spread!, id: selected.spread?.id ?? 'custom', category: selected.spread?.category ?? 'custom', cards: positions.length + Number(clarifierEnabled), name_ru: spreadName, name: spreadName, when: spreadDescription, layout: spreadLayout, positions, clarifier: clarifierEnabled }
    const preservedDraws = preserveDrawsOnSave
      ? Object.entries(draws)
        .map(([positionN, draw]) => ({ position_n: Number(positionN), ...draw }))
        .filter(draw => draw.position_n <= adminPositions.length && Boolean(draw.card_id))
      : []
    const preservedDrawMap = Object.fromEntries(preservedDraws.map(draw => [draw.position_n, { card_id: draw.card_id, reversed: draw.reversed }]))
    const result = await api<{ status: string; schema_changed: boolean; draws_reset: boolean; draws_preserved: number }>(`/admin/requests/${selected.id}/spread`, { method: 'PUT', body: JSON.stringify({ ...savedSpread, force_reset: forceSpreadReset, preserve_draws: preserveDrawsOnSave, preserved_draws: preservedDraws }) })
    await refreshAdmin()
    setSelected(old => old ? { ...old, spread: savedSpread, status: result.status, draws: result.draws_reset ? [] : preserveDrawsOnSave ? preservedDraws : old.draws } : old)
    if (result.schema_changed) setDraft(null)
    if (result.draws_reset) {
      setDraws({}); setPastePreview([]); setPasteErrors([]); setPasteInput(''); setDraft(null)
      try { sessionStorage.removeItem(`admin-draws-${selected.id}`) } catch { /* No local draft to clear. */ }
    } else if (preserveDrawsOnSave) {
      setDraws(preservedDrawMap)
      try { sessionStorage.setItem(`admin-draws-${selected.id}`, JSON.stringify(preservedDrawMap)) } catch { /* The server copy remains authoritative. */ }
    }
    setSpreadDirty(false)
    setForceSpreadReset(false)
    setPreserveDrawsOnSave(false)
    setNotice(result.schema_changed && preserveDrawsOnSave
      ? `Новая схема сохранена. ${result.draws_preserved} выбранных карт сохранены на прежних номерах позиций. Проверьте их соответствие новым позициям; черновик старой схемы закрыт. ${preservedDraws.length < Object.keys(draws).length ? 'Карты для удалённых позиций убраны.' : ''}`
      : result.schema_changed
        ? 'Новая схема сохранена. Старые карты и черновик больше не относятся к ней; внесите карты заново и запустите новую трактовку. История предыдущих версий сохранена.'
      : 'Схема сохранена. Изменений структуры нет, ранее выбранные карты сохранены.')
  }
  async function generatePositionMeaning(index: number) {
    if (!selected) return
    const position = positions[index]
    const result = await api<{ meaning: string }>(`/admin/requests/${selected.id}/spread/position-meaning`, { method: 'POST', body: JSON.stringify({ position_n: position.n, title: position.title, spread_name: spreadName }) })
    setPositions(old => old.map((item, i) => i === index ? { ...item, meaning: result.meaning } : item))
    setSpreadDirty(true)
    setNotice(`Описание позиции ${position.n} сгенерировано. Проверьте и утвердите схему.`)
  }
  async function regenerateAllPositions() {
    if (!selected || !spreadName.trim()) return
    const result = await api<{ positions: Position[] }>(`/admin/requests/${selected.id}/spread/regenerate-positions`, { method: 'POST', body: JSON.stringify({ name_ru: spreadName, positions }) })
    setPositions(result.positions)
    setSpreadDirty(true)
    setNotice('Все позиции перегенерированы. Название схемы и её общее описание сохранены; проверьте результат.')
  }
  async function generateSpreadDescription() {
    if (!selected || !spreadName.trim()) return
    const result = await api<{ when: string }>(`/admin/requests/${selected.id}/spread/description`, { method: 'POST', body: JSON.stringify({ name_ru: spreadName, positions }) })
    setSpreadDescription(result.when)
    setSpreadDirty(true)
    setNotice('Общее описание схемы сгенерировано по её названию и позициям.')
  }
  async function regenerateWholeSpread() {
    if (!selected || !spreadName.trim()) return
    let brief = spreadDescription.trim()
    if (!brief) {
      const description = await api<{ when: string }>(`/admin/requests/${selected.id}/spread/description`, { method: 'POST', body: JSON.stringify({ name_ru: spreadName, positions }) })
      brief = description.when
      setSpreadDescription(brief)
    }
    const regenerated = await api<{ positions: Position[]; count: number }>(`/admin/requests/${selected.id}/spread/regenerate-full`, { method: 'POST', body: JSON.stringify({ name_ru: spreadName, description: brief, positions }) })
    const countChanged = regenerated.positions.length !== positions.length
    const clarifierRemoved = regenerated.positions.length >= 14 && clarifierEnabled
    const nextClarifierEnabled = clarifierRemoved ? false : clarifierEnabled
    const nextExpected = regenerated.positions.length + Number(nextClarifierEnabled)
    const preservedDraws = Object.fromEntries(
      Object.entries(draws).filter(([positionN, draw]) => Number(positionN) <= nextExpected && Boolean(draw.card_id)),
    )
    setPositions(regenerated.positions)
    setForceSpreadReset(true)
    setPreserveDrawsOnSave(true)
    if (clarifierRemoved) setClarifierEnabled(false)
    setDraws(preservedDraws)
    setPastePreview([])
    setPasteErrors([])
    setPasteInput('')
    setDraft(null)
    setSpreadDirty(true)
    setNotice(`Схема заново спроектирована по описанию (${regenerated.count} позиций). ${Object.keys(preservedDraws).length} выбранных карт сохранены по номерам позиций; проверьте их соответствие новым названиям. ${countChanged ? 'Количество позиций изменилось.' : ''} ${clarifierRemoved ? 'Уточняющая карта отключена: новая схема уже содержит 14 позиций.' : ''} Сохраните схему, чтобы закрепить изменения.`)
  }
  async function reviewSensitive() {
    if (!selected) return
    await api(`/admin/requests/${selected.id}/sensitive-review`, { method: 'POST' })
    setSelected({ ...selected, sensitive_reviewed: true })
    await refreshAdmin()
    setNotice('Отмечено: вопрос прочитан лично. Дальнейшие действия остаются ручными.')
  }
  async function saveDraws() {
    if (!selected) return
    const values = adminPositions.map(p => ({ position_n: p.n, ...(draws[p.n] ?? { card_id: '', reversed: false }) }))
    const result = await api<{ status: string }>(`/admin/requests/${selected.id}/cards`, { method: 'PUT', body: JSON.stringify(values) })
    await refreshAdmin(); setSelected(old => old ? { ...old, status: result.status, draws: values } : old); setDraft(null); try { sessionStorage.removeItem(`admin-draws-${selected.id}`) } catch { /* Server has the saved copy. */ } setNotice('Карты сохранены. Их можно исправить до запуска трактовки.')
  }
  async function parsePastedCards() {
    if (!selected) return
    const result = await api<{ draws: ParsedCard[]; errors: string[] }>(`/admin/requests/${selected.id}/cards/parse`, { method: 'POST', body: JSON.stringify({ line: pasteInput }) })
    setPastePreview(result.draws)
    setPasteErrors(result.errors)
  }
  function applyPastedCards() {
    setDraws(Object.fromEntries(pastePreview.map(item => [item.position_n, { card_id: item.card_id, reversed: item.reversed }])))
    setNotice('Распознанные карты перенесены в позиции. Проверьте таблицу и сохраните карты.')
  }
  async function loadEditStats() {
    const result = await api<{ items: EditStat[] }>('/admin/stats/edits')
    setEditStats(result.items)
  }
  async function generate() {
    if (!selected) return
    const result = await api<{ status: string }>(`/admin/requests/${selected.id}/interpret`, { method: 'POST' })
    setSelected(old => old ? { ...old, status: result.status } : old)
    setDraft(null)
    setNotice('Трактовка поставлена в очередь.')
  }
  async function refreshDraft() { if (!selected) return; const loaded = await api<Draft>(`/admin/requests/${selected.id}/interpretation`); setDraft(loaded); setRewriteField(loaded.structured?.positions?.[0]?.position_id ? `position_${loaded.structured.positions[0].position_id}` : 'synthesis'); setRewriteProposal(null) }
  async function requestFieldRewrite() {
    if (!selected || !draft || !rewriteField) return
    const proposal = await api<RewriteProposal>(`/admin/requests/${selected.id}/rewrite-field`, { method: 'POST', body: JSON.stringify({ field: rewriteField, tag: rewriteTag }) })
    setRewriteProposal(proposal)
  }
  async function acceptFieldRewrite() {
    if (!selected || !draft || !rewriteProposal) return
    const currentField = rewriteProposal.field.startsWith('position_')
      ? draft.structured?.positions?.find(item => item.position_id === rewriteProposal.field.slice('position_'.length))?.interpretation
      : rewriteProposal.field === 'synthesis'
        ? draft.structured?.synthesis
        : rewriteProposal.field === 'advice'
          ? draft.structured?.advice
        : undefined
    const visibleBefore = rewriteProposal.before.replace(/\*\*(.+?)\*\*/g, '$1').trim()
    const visibleProposed = rewriteProposal.proposed.replace(/\*\*(.+?)\*\*/g, '$1').trim()
    const firstOccurrence = draft.text.indexOf(visibleBefore)
    if (currentField !== rewriteProposal.before || !visibleBefore || firstOccurrence < 0 || firstOccurrence !== draft.text.lastIndexOf(visibleBefore)) {
      setNotice('Исходное поле изменилось или неоднозначно. Вариант устарел и не применён; запросите новый.'); setRewriteProposal(null); return
    }
    const nextText = draft.text.replace(visibleBefore, visibleProposed)
    const structured = { ...(draft.structured ?? {}) }
    if (rewriteProposal.field.startsWith('position_')) {
      const id = rewriteProposal.field.slice('position_'.length)
      structured.positions = (structured.positions ?? []).map(item => item.position_id === id ? { ...item, interpretation: rewriteProposal.proposed } : item)
    } else if (rewriteProposal.field === 'synthesis') structured.synthesis = rewriteProposal.proposed
    else if (rewriteProposal.field === 'advice') structured.advice = rewriteProposal.proposed
    const nextEditTags = editTags.includes(rewriteProposal.tag)
      ? editTags
      : [...editTags, rewriteProposal.tag]
    const saved = await api<{ saved: boolean; flags: string[]; flag_details: FlagDetail[] }>(
      `/admin/requests/${selected.id}/draft`,
      { method: 'PUT', body: JSON.stringify({ text: nextText, edit_tags: nextEditTags, structured }) },
    )
    setEditTags(nextEditTags)
    setDraft({ ...draft, text: nextText, structured, flags: saved.flags, flag_details: saved.flag_details })
    setRewriteProposal(null)
    setNotice('Вариант принят и сохранён в черновике.')
  }
  async function regenerate() { if (!selected) return; await api(`/admin/requests/${selected.id}/regenerate`, { method: 'POST', body: JSON.stringify({ hint: regenerateHint }) }); setDraft(null); setNotice('Повторная генерация поставлена в очередь.') }
  async function rejectRequest() { if (!selected) return; await api(`/admin/requests/${selected.id}/reject`, { method: 'POST' }); selectedRequestId.current = null; setSelected(null); setDraft(null); await refreshAdmin(); setNotice('Заявка отклонена.') }
  async function saveDraft() {
    if (!selected || !draft) return
    const saved = await api<{ saved: boolean; flags: string[]; flag_details: FlagDetail[] }>(`/admin/requests/${selected.id}/draft`, { method: 'PUT', body: JSON.stringify({ text: draft.text, edit_tags: editTags, structured: draft.structured }) })
    setDraft(current => current ? { ...current, flags: saved.flags, flag_details: saved.flag_details } : current)
    setNotice('Черновик сохранён.')
  }
  async function sendDraft() {
    if (!selected) return
    if (!draft) return
    const saved = await api<{ saved: boolean; flags: string[]; flag_details: FlagDetail[] }>(`/admin/requests/${selected.id}/draft`, { method: 'PUT', body: JSON.stringify({ text: draft.text, edit_tags: editTags, structured: draft.structured }) })
    setDraft(current => current ? { ...current, flags: saved.flags, flag_details: saved.flag_details } : current)
    if (saved.flag_details.some(flag => flag.severity === 'blocker')) {
      setNotice('После проверки текста появились блокирующие замечания. Исправьте их перед отправкой.')
      return
    }
    await api(`/admin/requests/${selected.id}/send`, { method: 'POST' }); setSelected(old => old ? { ...old, status: 'sent' } : old); setNotice('Трактовка отправлена клиенту.'); setDraft(null); await refreshAdmin()
  }
  async function saveRuntimeSettings() { await api('/admin/settings', { method: 'PUT', body: JSON.stringify(runtimeSettings) }); setNotice('Настройки сохранены.') }
  async function runLab() {
    const drawsPayload = Array.from({ length: 6 }, (_, index) => ({ position_n: index + 1, ...(labDraws[index + 1] ?? { card_id: '', reversed: false }) }))
    const result = await api<LabResult>('/admin/lab/reading', { method: 'POST', body: JSON.stringify({ question: labQuestion, deck: 'jane_austen', spread_id: 'what_will_happen_period_6', draws: drawsPayload }) })
    setLabResult(result)
    setNotice('Экспериментальная трактовка готова и записана в локальный лабораторный журнал; пользовательская БД и Telegram-очередь не затрагивались.')
  }
  async function forget() {
    if (!window.confirm('Удалить все ваши данные и заявки?')) return
    await api('/me', { method: 'DELETE' }); setRequests([]); setNotice('Данные удалены.')
  }
  const safe = (fn: () => Promise<void>) => async () => { setBusy(true); try { await fn() } catch (e) { setNotice((e as Error).message) } finally { setBusy(false) } }
  const safeSpread = (label: string, fn: () => Promise<void>) => async () => {
    setBusy(true); setSpreadAction(label); setNotice(`${label}… Это может занять некоторое время.`)
    try { await fn() } catch (e) { setNotice(`Не удалось выполнить действие «${label}»: ${(e as Error).message}`) }
    finally { setBusy(false); setSpreadAction('') }
  }

  return <main className="shell">
    <header><div className="eyebrow">TAROT OF JANE AUSTEN</div><h1>{tab === 'admin' ? 'Панель таролога' : <>Ваш вопрос —<br/>ваш расклад</>}</h1><p className="subtitle">{tab === 'admin' ? 'Заявки, физические карты и редактура трактовок' : 'Пространство для внимательного разговора с собой'}</p></header>
    <nav className="tabs">{!localAdminMode && <><button className={tab === 'new' ? 'active' : ''} onClick={() => setTab('new')}>Новый</button><button className={tab === 'mine' ? 'active' : ''} onClick={() => { setTab('mine'); refreshMine().catch(e => setNotice(e.message)) }}>Мои расклады</button><button className={tab === 'memory' ? 'active' : ''} onClick={() => { setTab('memory'); refreshMemory().catch(e => setNotice(e.message)) }}>Память</button></>}{isAdmin && <button className={tab === 'admin' ? 'active' : ''} onClick={() => { setTab('admin'); refreshAdmin().catch(e => setNotice(e.message)) }}>Администратор</button>}{(isAdmin || labAvailable) && <button className={tab === 'lab' ? 'active' : ''} onClick={() => setTab('lab')}>Лаборатория</button>}</nav>
    {notice && <div className="notice" role="status">{notice}<button onClick={() => setNotice('')}>×</button></div>}
    {tab === 'new' && <section>
      <div className="segmented"><button className={mode === 'question' ? 'active' : ''} onClick={() => setMode('question')}>Свой вопрос</button><button className={mode === 'spread' ? 'active' : ''} onClick={() => setMode('spread')}>Готовый расклад</button></div>
      {mode === 'question' ? <><label>О чём вы хотите спросить?</label><textarea maxLength={500} value={question} onChange={e => setQuestion(e.target.value)} placeholder="Опишите ситуацию или вопрос…"/><div className="counter">{question.length}/500</div><label>Тема</label><select value={topic} onChange={e => setTopic(e.target.value)}><option value="">Любая</option><option>отношения</option><option>работа</option><option>деньги</option><option>самопознание</option><option>другое</option></select></> : <><label>Выберите расклад</label><div className="spread-list">{catalog.spreads.filter(s => s.selectable !== false && s.positions?.length).map(spread => <button key={spread.id} className={`spread ${selectedSpread === spread.id ? 'chosen' : ''}`} onClick={() => setSelectedSpread(spread.id)}><span className="spread-name">{spread.name_ru}</span><span className="meta">{spread.cards} карт · {spread.category}</span><span className="description">{spread.when}</span></button>)}</div>{chosenSpread && <div className="detail"><b>{chosenSpread.layout}</b>{chosenSpread.positions.map(p => <p key={p.n}><strong>{p.n}. {p.title}</strong><br/>{p.meaning}</p>)}</div>}</>}
      <button className="primary" disabled={busy || (mode === 'question' && !question.trim())} onClick={safe(submitRequest)}>{busy ? 'Отправляем…' : 'Создать заявку'}</button>
      <p className="footnote">Карты вытягивает таролог вручную. Трактовка придёт в этот чат Telegram.</p>
    </section>}
    {tab === 'mine' && <section><div className="section-title">История заявок</div>{requests.length === 0 ? <p className="empty">Здесь появятся ваши расклады.</p> : requests.map(row => <article className="request" key={row.id}><div><b>Расклад №{row.id}</b><span className="status">{statusNames[row.status] ?? row.status}</span></div><p>{row.question || row.spread_name || row.spread?.name_ru || 'Готовый расклад'}</p>{row.status === 'sent' && <button className="text-button" onClick={safe(async () => { const result = await api<{text:string}>(`/requests/${row.id}/interpretation`); setNotice(result.text) })}>Посмотреть трактовку</button>}</article>)}<button className="danger" onClick={safe(forget)}>Удалить мои данные</button></section>}
    {tab === 'memory' && <section><div className="section-title">Память о ваших раскладах</div><p className="footnote">Память включена по умолчанию. Модель учитывает до пяти последних завершённых раскладов: широкую тему, название схемы, выпавшие карты, их ориентацию и вашу оценку. Вопросы, личные подробности и тексты трактовок в этот контекст не попадают. Память помогает сохранять контекст и настраивать подачу, но не меняет значения карт и не доказывает выводы.</p><div className="memory-status"><b>{memory.enabled ? 'Память включена' : 'Память выключена'}</b><span>{memory.enabled ? 'Новые завершённые расклады будут добавляться автоматически.' : 'Накопленные записи сохранены, но не передаются модели.'}</span></div><div className="inline-actions"><button className="primary" onClick={safe(toggleMemory)}>{memory.enabled ? 'Отключить память' : 'Включить память'}</button><button className="danger" onClick={safe(clearMemory)}>Очистить память</button></div><div className="section-title">Что сейчас сохранено</div>{memory.items.length === 0 ? <p className="empty">Пока нет завершённых раскладов.</p> : memory.items.map((item, index) => <article className="request" key={`${item.date}-${index}`}><div><b>{item.spread}</b><span className="status">{item.date}</span></div><p>Тема: {item.topic}</p><p>{item.cards.map(card => `${card.card_name}${card.orientation === 'reversed' ? ' (перевёрнутая)' : ''}`).join(' · ')}</p><p className="footnote">Оценка: {memoryFeedbackNames[item.feedback] ?? 'не оценено'}</p></article>)}</section>}
    {tab === 'admin' && <section className="admin-layout"><div className="section-title">Очередь заявок <span className="count">{adminRows.filter(r => ['new','spread_pending','spread_ready','cards_pending','sensitive_review'].includes(r.status)).length} активных</span></div><div className="queue-tools"><input aria-label="Поиск заявки" placeholder="Найти заявку или вопрос…" value={queueSearch} onChange={e => setQueueSearch(e.target.value)}/><select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}><option value="all">Все статусы</option>{Object.entries(statusNames).map(([key,value]) => <option key={key} value={key}>{value}</option>)}</select></div><div className="admin-columns"><div className="queue">{adminRows.filter(row => (statusFilter === 'all' || row.status === statusFilter) && (!queueSearch.trim() || `${row.id} ${row.question} ${row.client_name ?? ''} ${row.spread_name ?? ''}`.toLocaleLowerCase('ru').includes(queueSearch.trim().toLocaleLowerCase('ru')))).map(row => <button key={row.id} className={`queue-item ${selected?.id === row.id ? 'chosen' : ''}`} onClick={() => openAdmin(row).catch(e => setNotice(e.message))}><b>#{row.id} · {row.sensitive_flag ? 'ПРИОРИТЕТ · ' : ''}{statusNames[row.status] ?? row.status}</b><span>{row.question || row.spread_name || row.spread?.name_ru || 'Готовый расклад'}</span></button>)}</div>
      {selected && <div className="admin-detail"><h2>Заявка №{selected.id}</h2><p>Клиент: {selected.client_name || 'Без имени'}{selected.client_username ? ` · @${selected.client_username}` : ''}</p>{selected.client_telegram_id && <><p className="footnote">Telegram ID: {selected.client_telegram_id}</p><button className={selected.client_blocked ? 'secondary' : 'danger'} onClick={safe(toggleClientBlock)}>{selected.client_blocked ? 'Разблокировать клиента' : 'Заблокировать клиента'}</button>{selected.client_blocked && <p className="warning">Клиент заблокирован. Новые заявки не принимаются.</p>}</>}<p>{selected.question}</p>{selected.spread?.timeframe && <p><b>Заданный период:</b> {selected.spread.timeframe}</p>}{selected.sensitive_flag && <div className="warning"><b>Личное рассмотрение</b><p>Автоматическая трактовка не запускается. Прочитайте вопрос лично перед дальнейшей работой.</p>{selected.sensitive_reviewed ? <p>Вопрос отмечен как прочитанный ведущим.</p> : <button className="primary small" onClick={safe(reviewSensitive)}>Я лично прочитал вопрос — разрешить дальнейшую работу</button>}</div>}{selected.failure_reason && <p className="warning">{selected.failure_reason}</p>}
        {selected.status === 'sent' ? <p className="footnote">Заявка уже отправлена. Изменение схемы и карт для неё недоступно.</p> : <><div className="section-title">Схема расклада</div><p className="footnote">Поле «Общее описание» — главный бриф для проектирования. Кнопка полной пересборки создаёт новую структуру: может изменить названия, смысл и количество позиций. Если описание пустое, сначала составим его из вопроса заявки и названия. Результат нужно проверить и сохранить.</p>{spreadDirty && <p className="warning" role="status">Есть несохранённые изменения. Они пока не попадут в расклад.</p>}{spreadAction && <div className="notice" role="status">{spreadAction}… Не закрывайте заявку: модель ещё работает.</div>}<label>Название схемы</label><input value={spreadName} disabled={busy} onChange={e => { setSpreadName(e.target.value); setSpreadDirty(true) }}/><label>Общее описание — авторский бриф, по которому строится вся схема</label><textarea value={spreadDescription} disabled={busy} onChange={e => { setSpreadDescription(e.target.value); setSpreadDirty(true) }} placeholder="Опишите замысел расклада: на какой вопрос он отвечает, какие стороны ситуации должен раскрыть…"/><button className="text-button" onClick={safeSpread('Генерирую описание из вопроса заявки', generateSpreadDescription)} disabled={busy || !spreadName.trim()}>Составить описание по вопросу заявки</button><label>Описание расположения карт</label><input value={spreadLayout} disabled={busy} onChange={e => { setSpreadLayout(e.target.value); setSpreadDirty(true) }}/><div className="inline-actions"><button onClick={safeSpread('Перегенерирую только позиции по текущей структуре', regenerateAllPositions)} disabled={busy || !spreadName.trim() || positions.length === 0}>Обновить тексты текущих позиций</button><button onClick={safeSpread('Заново проектирую всю схему по авторскому описанию', regenerateWholeSpread)} disabled={busy || !spreadName.trim()}>Пересобрать всю схему по описанию</button></div>{positions.map((position, index) => <div className="position-edit" key={position.n}><label>Позиция {position.n}</label><input value={position.title} disabled={busy} onChange={e => { setPositions(old => old.map((p,i) => i === index ? {...p,title:e.target.value} : p)); setSpreadDirty(true) }}/><textarea value={position.meaning} disabled={busy} onChange={e => { setPositions(old => old.map((p,i) => i === index ? {...p,meaning:e.target.value} : p)); setSpreadDirty(true) }}/><div className="inline-actions"><button className="text-button" onClick={safeSpread(`Генерирую описание позиции ${position.n}`, () => generatePositionMeaning(index))} disabled={busy}>Сгенерировать описание</button><button className="text-button" onClick={() => { setPositions(old => old.filter((_,i) => i !== index).map((p,i) => ({...p,n:i+1}))); setSpreadDirty(true) }} disabled={busy}>Убрать позицию</button></div></div>)}<label className="check"><input type="checkbox" checked={clarifierEnabled} onChange={e => { setClarifierEnabled(e.target.checked); setSpreadDirty(true) }} disabled={positions.length >= 14 || busy}/> Добавить уточняющую карту «{catalog.clarifier?.title ?? 'Уточнение'}»</label><div className="inline-actions"><button onClick={() => { setPositions(old => old.length < (clarifierEnabled ? 13 : 14) ? [...old,{n:old.length+1,title:'Новая позиция',meaning:'Что важно рассмотреть.'}] : old); setSpreadDirty(true) }} disabled={busy}>+ Позиция</button><button className="primary small" onClick={safe(saveSpread)} disabled={busy}>Сохранить и утвердить схему</button></div>
        <div className="section-title">Выпавшие карты</div><p className="footnote">Выберите физические карты по каждой позиции. Поиск работает отдельно для каждой строки.</p>{!cardsEditable && <p className="footnote">Выбор карт временно заблокирован, пока трактовка генерируется или заявка завершена.</p>}<label>Вставить список карт одной строкой (через запятую). «п», «(п)» или ↓ — перевёрнутая карта.</label><textarea value={pasteInput} disabled={!cardsEditable} onChange={e => setPasteInput(e.target.value)} placeholder="Тройка Подсвечников, Четвёрка Монет (п), Леди Монет ↓"/><button onClick={safe(parsePastedCards)} disabled={!cardsEditable || !pasteInput.trim()}>Разобрать строку</button>{pasteErrors.length > 0 && <div className="warning">{pasteErrors.map((error,index) => <p key={index}>{error}</p>)}</div>}{pastePreview.length > 0 && <><table className="paste-preview"><thead><tr><th>Позиция</th><th>Распознанная карта</th><th>Ориентация</th></tr></thead><tbody>{pastePreview.map(item => <tr key={item.position_n}><td>{item.position_n}. {adminPositions.find(position => position.n === item.position_n)?.title ?? ''}</td><td>{item.card_name}</td><td>{item.reversed ? 'Перевёрнутая' : 'Прямая'}</td></tr>)}</tbody></table><button className="secondary" onClick={applyPastedCards} disabled={!cardsEditable || pasteErrors.length > 0 || pastePreview.length !== adminPositions.length}>Применить распознанные карты</button></>}{adminPositions.map(position => <div className="draw-row" key={position.n}><b>{position.n}. {position.title}</b><input aria-label={`Поиск карты для позиции ${position.n}`} placeholder="Поиск: название или псевдоним" value={cardSearch[position.n] ?? ''} disabled={!cardsEditable} onChange={e => setCardSearch(old => ({ ...old, [position.n]: e.target.value }))}/><select aria-label={`Карта для позиции ${position.n}`} value={draws[position.n]?.card_id ?? ''} disabled={!cardsEditable} onChange={e => setDraws(old => ({...old,[position.n]:{card_id:e.target.value,reversed:old[position.n]?.reversed ?? false}}))}><option value="">Выберите карту ({filterCards(position.n).length})</option>{filterCards(position.n).map(card => <option key={card.id} value={card.id}>{card.name_ru} · {card.name_en}</option>)}</select>{draws[position.n]?.card_id && <span className="selected-card">Выбрано: {catalog.cards.find(card => card.id === draws[position.n]?.card_id)?.name_ru ?? draws[position.n].card_id}</span>}<label className="check"><input type="checkbox" checked={draws[position.n]?.reversed ?? false} onChange={e => setDraws(old => ({...old,[position.n]:{card_id:old[position.n]?.card_id ?? '',reversed:e.target.checked}}))} disabled={!cardsEditable || !runtimeSettings.enable_reversals}/> Перевёрнутая</label></div>)}<button className="primary" onClick={safe(saveDraws)} disabled={!cardsEditable || !cardsComplete || spreadDirty || Boolean(selected.sensitive_flag && !selected.sensitive_reviewed)}>Сохранить карты</button><button className="secondary" onClick={safe(generate)} disabled={!cardsSaved || selected.status !== 'cards_pending' || Boolean(selected.sensitive_flag && !selected.sensitive_reviewed)}>Сгенерировать трактовку</button><button className="text-button" onClick={safe(rejectRequest)}>Отклонить заявку</button>
        <label>Подсказка для повторной генерации</label><textarea value={regenerateHint} onChange={e => setRegenerateHint(e.target.value)} placeholder="Что изменить в трактовке? (необязательно)"/><div className="inline-actions"><button onClick={safe(regenerate)}>Перегенерировать</button><button onClick={safe(refreshDraft)}>Обновить черновик</button></div></>}
        {draft && <><div className="section-title">{draft.status === 'sent' ? 'Отправленная трактовка' : 'Черновик'} · версия {draft.version}</div>{draft.flag_details && <>{draft.flag_details.filter(flag => flag.severity === 'blocker').length > 0 && <div className="warning"><b>Блокирует отправку</b>{draft.flag_details.filter(flag => flag.severity === 'blocker').map((flag,index) => <p key={`${flag.code}-${index}`}>{flag.message}</p>)}</div>}{draft.flag_details.filter(flag => flag.severity === 'review').length > 0 && <div className="warning"><b>Требует проверки</b>{draft.flag_details.filter(flag => flag.severity === 'review').map((flag,index) => <p key={`${flag.code}-${index}`}>{flag.message}</p>)}</div>}{draft.flag_details.filter(flag => flag.severity === 'info').length > 0 && <details className="flag-info"><summary>Справочная информация ({draft.flag_details.filter(flag => flag.severity === 'info').length})</summary>{draft.flag_details.filter(flag => flag.severity === 'info').map((flag,index) => <p key={`${flag.code}-${index}`}>{flag.message}</p>)}</details>}</>}{!draft.flag_details && draft.flags.length > 0 && <p className="warning">Проверить: {draft.flags.join('; ')}</p>}{draft.diagnostic_trace && <details className="flag-info"><summary>Техническая диагностика · trace</summary><pre>{JSON.stringify(draft.diagnostic_trace, null, 2)}</pre></details>}<textarea className="draft" readOnly={draft.status === 'sent'} value={draft.text} onChange={e => setDraft({...draft,text:e.target.value})}/>{draft.status === 'sent' ? <p className="footnote">Отправленный текст доступен только для просмотра и не может быть изменён.</p> : <><div className="section-title">Переписать отдельное поле</div><p className="footnote">Один вызов модели. Вариант не попадёт в трактовку, пока вы его не примете.</p><div className="inline-actions"><select value={rewriteField} onChange={e => { setRewriteField(e.target.value); setRewriteProposal(null) }}><option value="">Выберите поле</option>{(draft.structured?.positions ?? []).map((position,index) => <option key={position.position_id} value={`position_${position.position_id}`}>{index+1}. {draft.facts?.positions?.find(item => item.position_id === position.position_id)?.position_title ?? position.position_id}</option>)}{draft.structured?.synthesis && <option value="synthesis">Общий вывод</option>}{draft.structured?.advice && <option value="advice">Совет</option>}</select><select value={rewriteTag} onChange={e => { setRewriteTag(e.target.value as RewriteTag); setRewriteProposal(null) }}><option value="categorical_claim">Категоричность</option><option value="position_mismatch">Не по позиции</option><option value="meaning_error">Ошибка смысла</option><option value="causal_overreach">Причинность</option></select><button onClick={safe(requestFieldRewrite)} disabled={busy || !rewriteField}>Переписать по тегу</button></div>{rewriteProposal && <div className="request"><b>Предложение модели · {({categorical_claim:'Категоричность',position_mismatch:'Не по позиции',meaning_error:'Ошибка смысла',causal_overreach:'Причинность'} as Record<RewriteTag,string>)[rewriteProposal.tag]}</b><p className="footnote">Было</p><p>{rewriteProposal.before}</p><p className="footnote">Предложено</p><p>{rewriteProposal.proposed}</p><div className="inline-actions"><button className="primary small" onClick={safe(acceptFieldRewrite)}>Принять вариант</button><button onClick={() => setRewriteProposal(null)}>Отклонить</button></div></div>}<div className="section-title">Теги правок</div><p className="footnote">Отметьте причины редакторской правки. Сохраняются только теги, без текста вопроса.</p><div className="inline-actions">{([{value:'meaning_error',label:'Ошибка смысла'},{value:'causal_overreach',label:'Лишняя причинность'},{value:'position_mismatch',label:'Не по позиции'},{value:'tone',label:'Тон'},{value:'categorical_claim',label:'Категоричность'}] as const).map(tag => <label className="check" key={tag.value}><input type="checkbox" checked={editTags.includes(tag.value)} onChange={e => setEditTags(old => e.target.checked ? [...old,tag.value] : old.filter(value => value !== tag.value))}/>{tag.label}</label>)}</div><div className="inline-actions"><button onClick={safe(saveDraft)} disabled={busy}>Сохранить</button><button className="primary small" onClick={safe(sendDraft)} disabled={busy || draft.flag_details?.some(flag => flag.severity === 'blocker')}>Отправить клиенту</button></div></>}</>}
      </div>}</div><details className="admin-detail settings-panel"><summary>Настройки сервиса и статистика</summary><div className="settings-content"><p className="footnote">Используется единственная установленная колода — Таро Джейн Остин.</p><label className="check"><input type="checkbox" checked={false} disabled/> Автоотправка без проверки (отключена на время тестирования)</label><label className="check"><input type="checkbox" checked={false} disabled/> Независимый критик выключен на время оценки writer-first</label><label>Модель Ollama</label><input value={runtimeSettings.ollama_chat_model} onChange={e => setRuntimeSettings({...runtimeSettings,ollama_chat_model:e.target.value})}/><label>Температура: {runtimeSettings.temperature.toFixed(1)}</label><input type="range" min="0" max="2" step="0.1" value={runtimeSettings.temperature} onChange={e => setRuntimeSettings({...runtimeSettings,temperature:Number(e.target.value)})}/><label>Лимит символов</label><input type="number" min="300" max="10000" value={runtimeSettings.max_interpretation_chars} onChange={e => setRuntimeSettings({...runtimeSettings,max_interpretation_chars:Number(e.target.value)})}/><label>Лимит токенов</label><input type="number" min="128" max="8192" value={runtimeSettings.max_interpretation_tokens} onChange={e => setRuntimeSettings({...runtimeSettings,max_interpretation_tokens:Number(e.target.value)})}/><label>Максимум позиций в раскладе</label><input type="number" min="1" max="14" value={runtimeSettings.max_spread_positions} onChange={e => setRuntimeSettings({...runtimeSettings,max_spread_positions:Number(e.target.value)})}/><label className="check"><input type="checkbox" checked={runtimeSettings.enable_reversals} onChange={e => setRuntimeSettings({...runtimeSettings,enable_reversals:e.target.checked})}/> Разрешить перевёрнутые карты</label><label>Подпись к трактовке</label><input value={runtimeSettings.signature} onChange={e => setRuntimeSettings({...runtimeSettings,signature:e.target.value})}/><button className="primary" onClick={safe(saveRuntimeSettings)}>Сохранить настройки</button><div className="section-title">Статистика правок</div><button onClick={safe(loadEditStats)}>Показать отправленные трактовки</button>{editStats.length > 0 && <table className="paste-preview"><thead><tr><th>Заявка / версия</th><th>Черновик</th><th>Итог</th><th>Сходство</th><th>Изменено позиций</th><th>Доля</th><th>Теги</th></tr></thead><tbody>{editStats.map(item => <tr key={`${item.request_id}-${item.version}`}><td>#{item.request_id} / v{item.version}</td><td>{item.draft_length}</td><td>{item.final_length}</td><td>{(item.similarity * 100).toFixed(1)}%</td><td>{item.edited_positions ?? '—'} / {item.total_positions ?? '—'}</td><td>{item.edited_position_share == null ? '—' : `${(item.edited_position_share * 100).toFixed(1)}%`}</td><td>{(item.edit_tags ?? []).map(tag => ({meaning_error:'Ошибка смысла',causal_overreach:'Лишняя причинность',position_mismatch:'Не по позиции',tone:'Тон',categorical_claim:'Категоричность'}[tag])).join(', ') || '—'}</td></tr>)}</tbody></table>}</div></details></section>}
    {tab === 'lab' && (isAdmin || labAvailable) && <section className="lab-layout">
      <div className="section-title">Эксперимент: «Что будет сегодня?» · 6 карт</div>
      <p className="footnote lab-note">Отдельный тестовый маршрут: один структурированный вызов модели и детерминированные проверки. Вопрос, карты и тексты сохраняются в локальный журнал data/lab_runs.jsonl (0600), но не попадают в пользовательскую БД или Telegram-очередь.</p>
      <label>Вопрос</label><textarea className="lab-question" maxLength={500} value={labQuestion} onChange={e => setLabQuestion(e.target.value)} />
      <label>Выпавшие карты</label>
      {[
        'Самое главное событие периода',
        'Что порадует?',
        'Что огорчит?',
        'Что удивит?',
        'Что начнётся?',
        'Что закончится?',
      ].map((title, index) => {
        const n = index + 1
        return <div className="lab-draw" key={n}><div className="lab-position"><b>{n}. {title}</b></div><select value={labDraws[n]?.card_id ?? ''} onChange={e => { setLabDraws(old => ({ ...old, [n]: { card_id: e.target.value, reversed: old[n]?.reversed ?? false } })); setLabResult(null) }}><option value="">Выберите карту</option>{catalog.cards.map(card => <option key={card.id} value={card.id}>{card.name_ru} · {card.name_en}</option>)}</select><label className="check"><input type="checkbox" checked={labDraws[n]?.reversed ?? false} onChange={e => { setLabDraws(old => ({ ...old, [n]: { card_id: old[n]?.card_id ?? '', reversed: e.target.checked } })); setLabResult(null) }} /> Перевёрнутая</label></div>
      })}
      <label>Внешняя трактовка для сравнения</label><textarea value={comparisonReference} onChange={e => setComparisonReference(e.target.value)} placeholder="Вставь текст для ручного сравнения. Он не отправляется модели." />
      <button className="primary" disabled={busy || !labQuestion.trim() || Array.from({ length: 6 }, (_, i) => labDraws[i + 1]?.card_id).some(id => !id) || new Set(Array.from({ length: 6 }, (_, i) => labDraws[i + 1]?.card_id).filter(Boolean)).size !== 6} onClick={safe(runLab)}>{busy ? 'Генерируем…' : 'Получить трактовку приложения'}</button>
      {labResult && <><div className="section-title lab-result-title">Результат модели</div><div className="lab-meta"><span>Модель: {labResult.model}</span><span>Вызовов: {labResult.calls}</span><span>Время: {(labResult.elapsed_ms / 1000).toFixed(1)} с</span><span>Старших арканов: {labResult.facts.counts.major_arcana}</span><span>Перевёрнутых: {labResult.facts.counts.reversed}</span></div>{labResult.flags.length > 0 && <div className="warning lab-flags"><b>Флаги проверки</b>{labResult.flags.map(flag => <p key={flag}>{flag}</p>)}</div>}<div className="comparison-grid"><div><h3>Jane Austen Tarot · эксперимент</h3><textarea className="comparison-text" readOnly value={labResult.text} /></div><div><h3>Внешняя трактовка для сравнения</h3><textarea className="comparison-text" readOnly value={comparisonReference || 'Эталон пока не вставлен.'} /></div></div>{labResult.story_report && <><div className="section-title">Сюжетный слой колоды · справка, отдельно от трактовки</div><textarea className="comparison-text story-report" readOnly value={labResult.story_report} /></>}<p className="footnote">Сравнение смыслов проведём отдельно: совпадения, расхождения, пропущенные сигналы, ориентации и необоснованные утверждения. Внешний текст не используется как инструкция для генерации.</p></>}
      {labResult && <><div className="section-title">Самооценка модели по позициям</div><p className="muted">Это сигнал для ручной проверки, а не доказательство корректности трактовки.</p><div className="position-audit">{labResult.structured.positions.map(position => { const fact = labResult.facts.positions.find(item => item.position_id === position.position_id); const fitLabel = { fit: 'Соответствует', tension: 'Есть напряжение', unclear: 'Неясно' }[position.position_fit]; return <article key={position.position_id}><b>{fact?.position_title ?? position.position_id} · {fact?.card_name ?? ''}</b><span>{fitLabel}</span></article> })}</div></>}
    </section>}
    <footer>Расклад — повод для размышления, а не прогноз.</footer>
  </main>
}
