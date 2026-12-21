import { useEffect, useMemo, useState } from 'react'

declare global { interface Window { Telegram?: { WebApp?: { initData: string; ready(): void; expand(): void; themeParams?: Record<string, string>; colorScheme?: string; onEvent(event: string, handler: () => void): void; offEvent(event: string, handler: () => void): void } } } }
type Position = { n: number; title: string; meaning: string }
type Spread = { id: string; name_ru: string; category: string; cards: number; when: string; layout: string; positions: Position[]; tips?: string[] }
type Card = { id: string; name_ru: string; name_en: string; aliases_ru: string[] }
type Deck = { id: string; name: string }
type RequestRow = { id: number; status: string; question: string; spread_name?: string; spread?: Spread; client_name?: string; failure_reason?: string }
type Draft = { id: number; version: number; text: string; flags: string[] }
type RuntimeSettings = { default_deck: string; auto_send: boolean; ollama_chat_model: string; temperature: number; max_interpretation_chars: number; max_interpretation_tokens: number; max_spread_positions: number; enable_reversals: boolean; signature: string }
type LabDraw = { card_id: string; reversed: boolean }
type LabResult = { text: string; story_report: string; model: string; flags: string[]; calls: number; elapsed_ms: number; structured: { positions: { position_id: string; position_fit: 'fit' | 'tension' | 'unclear'; position_reason: string; ending_target: string }[] }; facts: { positions: { position_id: string; position_title: string; card_name: string }[]; counts: { major_arcana: number; reversed: number; suits: Record<string, number>; pip_numbers: Record<string, number>; strong_repeated_number_motifs: Record<string, number> } } }

const API = '/api'
const statusNames: Record<string, string> = { new: 'Новая', spread_pending: 'Подбираем схему', spread_ready: 'Схема готова', cards_pending: 'Ожидаем карты', interpreting: 'Готовим трактовку', draft_ready: 'Черновик готов', sent: 'Отправлено', rejected: 'Отклонено', failed: 'Ошибка' }

export default function App() {
  const tg = window.Telegram?.WebApp
  const [tab, setTab] = useState<'new' | 'mine' | 'admin' | 'lab'>('new')
  const [mode, setMode] = useState<'question' | 'spread'>('question')
  const [question, setQuestion] = useState('')
  const [topic, setTopic] = useState('')
  const [deck, setDeck] = useState('jane_austen')
  const [catalog, setCatalog] = useState<{ cards: Card[]; spreads: Spread[] }>({ cards: [], spreads: [] })
  const [decks, setDecks] = useState<Deck[]>([])
  const [requests, setRequests] = useState<RequestRow[]>([])
  const [adminRows, setAdminRows] = useState<RequestRow[]>([])
  const [selectedSpread, setSelectedSpread] = useState('three_ppf')
  const [selected, setSelected] = useState<RequestRow | null>(null)
  const [positions, setPositions] = useState<Position[]>([])
  const [draws, setDraws] = useState<Record<number, { card_id: string; reversed: boolean }>>({})
  const [search, setSearch] = useState('')
  const [draft, setDraft] = useState<Draft | null>(null)
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [isAdmin, setIsAdmin] = useState(false)
  const [labAvailable, setLabAvailable] = useState(false)
  const [statusFilter, setStatusFilter] = useState('all')
  const [regenerateHint, setRegenerateHint] = useState('')
  const [labQuestion, setLabQuestion] = useState('Что будет сегодня, 21 декабря 2026 года? Кверент: Степан. Срок: в течение суток.')
  const [labDraws, setLabDraws] = useState<Record<number, LabDraw>>({
    1: { card_id: 'quills_09', reversed: false },
    2: { card_id: 'coins_lord', reversed: false },
    3: { card_id: 'teacups_09', reversed: false },
    4: { card_id: 'teacups_lady', reversed: false },
    5: { card_id: 'candles_02', reversed: false },
    6: { card_id: 'coins_01', reversed: true },
  })
  const [deepseekReference, setDeepseekReference] = useState(`Расклад «Что будет» на сегодняшний день\nКверент: Степан. Срок: в течение суток. Колода: Таро Джейн Остин.\n\n1. Самое главное событие периода — 9 Перья (9 Мечей): сильное ментальное напряжение, тревожность, бессонница или тяжёлые раздумья; проблема, страх или накручивание себя. Важно помнить: страх может быть сильнее реальной угрозы.\n\n2. Что порадует? — Лорд Монеты (Король Пентаклей): твёрдая почва под ногами, практическая польза, поддержка влиятельного/состоятельного мужчины, удачное решение материального или рабочего вопроса, собственная собранность.\n\n3. Что огорчит? — 9 Чайных чашек (9 Кубков): завышенные ожидания, самоуспокоенность или излишества; приятное времяпрепровождение может не дать полного удовлетворения. Возможен диссонанс внешнего благополучия и внутренней тревоги.\n\n4. Что удивит? — Леди Чайных чашек (Королева Кубков): чуткость, интуиция, душевная теплота, вероятно со стороны женщины или неожиданная мягкость самого Степана.\n\n5. Что начнётся? — 2 Подсвечники (2 Жезлов): планирование, выбор направления, новый замысел, проект или поиск вариантов.\n\n6. Что закончится? — Туз Монет перевёрнутый (Туз Пентаклей): завершится ожидание материальной выгоды или старта финансового проекта; возможна задержка покупки/выплаты либо отказ от иллюзии быстрой наживы.\n\nИтог: контраст внутренней тревоги и внешней опоры; не накручивать себя, опираться на факты, ожидания лёгкого праздника или быстрой выгоды могут не оправдаться, зато появятся новый горизонт планирования и душевная поддержка.`)
  const [labResult, setLabResult] = useState<LabResult | null>(null)
  const [runtimeSettings, setRuntimeSettings] = useState<RuntimeSettings>({ default_deck: 'jane_austen', auto_send: false, ollama_chat_model: 'qwen3.5:9b', temperature: 0.7, max_interpretation_chars: 2500, max_interpretation_tokens: 1600, max_spread_positions: 10, enable_reversals: false, signature: 'Расклад — повод для размышления, а не прогноз' })
  const initData = tg?.initData ?? ''

  async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await fetch(`${API}${path}`, { ...init, headers: { 'Content-Type': 'application/json', 'X-Telegram-Init-Data': initData, ...init.headers } })
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Ошибка ${response.status}`)
    return response.status === 204 ? undefined as T : response.json()
  }
  async function refreshMine() { setRequests(await api<RequestRow[]>('/requests')) }
  async function refreshAdmin() {
    try { const [rows, settings] = await Promise.all([api<RequestRow[]>('/admin/requests'), api<RuntimeSettings>('/admin/settings')]); setAdminRows(rows); setRuntimeSettings(settings); setIsAdmin(true) } catch { setIsAdmin(false) }
  }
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
      const [decksResult, mineResult, adminResult, settingsResult] = await Promise.allSettled([
        api<{ items: Deck[]; default_deck: string }>('/decks'),
        api<RequestRow[]>('/requests'),
        api<RequestRow[]>('/admin/requests'),
        api<RuntimeSettings>('/admin/settings'),
      ])
      if (decksResult.status === 'fulfilled') {
        setDecks(decksResult.value.items)
        const initialDeck = decksResult.value.items.find(item => item.id === decksResult.value.default_deck) ?? decksResult.value.items[0]
        if (initialDeck) {
          setDeck(initialDeck.id)
          const initialCatalog = await api<{ cards: Card[]; spreads: Spread[] }>(`/catalog?deck=${encodeURIComponent(initialDeck.id)}`)
          if (!cancelled) {
            setCatalog(initialCatalog)
            setSelectedSpread(initialCatalog.spreads.find(item => item.positions?.length)?.id ?? '')
          }
        }
      }
      if (cancelled) return
      if (mineResult.status === 'fulfilled') setRequests(mineResult.value)
      if (adminResult.status === 'fulfilled' && settingsResult.status === 'fulfilled') {
        setAdminRows(adminResult.value); setRuntimeSettings(settingsResult.value); setIsAdmin(true)
        const requestParam = new URLSearchParams(window.location.search).get('request')
        const target = requestParam ? adminResult.value.find(row => row.id === Number(requestParam)) : undefined
        if (target) { setTab('admin'); void openAdmin(target) }
      } else {
        const labResult = await api<{ available: boolean }>('/lab/available').catch(() => ({ available: false }))
        if (!cancelled && labResult.available) setLabAvailable(true)
      }
      const failed = [decksResult, mineResult].find(result => result.status === 'rejected')
      if (failed?.status === 'rejected') setNotice(failed.reason instanceof Error ? failed.reason.message : 'Не удалось загрузить данные')
    }
    void initialize()
    return () => { cancelled = true; tg?.offEvent('themeChanged', applyTheme) }
    // Initial Telegram session and API bootstrap are read once on mount.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const chosenSpread = catalog.spreads.find(s => s.id === selectedSpread)
  const filteredCards = useMemo(() => catalog.cards.filter(card => [card.name_ru, card.name_en, ...card.aliases_ru].join(' ').toLowerCase().includes(search.toLowerCase())), [catalog.cards, search])

  async function loadDeck(deckId: string) { const next = await api<{ cards: Card[]; spreads: Spread[] }>(`/catalog?deck=${encodeURIComponent(deckId)}`); setDeck(deckId); setCatalog(next); setSelectedSpread(next.spreads.find(item => item.positions?.length)?.id ?? ''); setLabDraws({}); setLabResult(null) }
  async function submitRequest() {
    setBusy(true); setNotice('')
    try {
      const result = await api<{ id: number; status: string; requires_attention: boolean }>('/requests', { method: 'POST', body: JSON.stringify({ question: mode === 'question' ? question : '', topic: topic || null, spread_id: mode === 'spread' ? selectedSpread : null, deck }) })
      setNotice(result.requires_attention ? 'Заявка отмечена как требующая внимания таролога.' : `Заявка №${result.id} принята.`)
      setQuestion(''); await refreshMine(); setTab('mine')
    } catch (e) { setNotice((e as Error).message) } finally { setBusy(false) }
  }
  async function openAdmin(row: RequestRow) {
    setSelected(row); setPositions(row.spread?.positions ?? []); setDraws({}); setDraft(null); setSearch(''); setRegenerateHint('')
    try { const item = await api<Draft>(`/admin/requests/${row.id}/interpretation`); setDraft(item) } catch { /* no draft yet */ }
  }
  async function saveSpread() {
    if (!selected) return
    await api(`/admin/requests/${selected.id}/spread`, { method: 'PUT', body: JSON.stringify({ ...selected.spread, positions }) })
    await refreshAdmin(); setNotice('Схема сохранена и утверждена.')
  }
  async function saveDraws() {
    if (!selected) return
    const values = positions.map(p => ({ position_n: p.n, ...(draws[p.n] ?? { card_id: '', reversed: false }) }))
    await api(`/admin/requests/${selected.id}/cards`, { method: 'PUT', body: JSON.stringify(values) })
    await refreshAdmin(); setNotice('Карты сохранены.')
  }
  async function generate() {
    if (!selected) return
    await api(`/admin/requests/${selected.id}/interpret`, { method: 'POST' }); setNotice('Трактовка поставлена в очередь.')
  }
  async function refreshDraft() { if (!selected) return; setDraft(await api<Draft>(`/admin/requests/${selected.id}/interpretation`)) }
  async function regenerate() { if (!selected) return; await api(`/admin/requests/${selected.id}/regenerate`, { method: 'POST', body: JSON.stringify({ hint: regenerateHint }) }); setDraft(null); setNotice('Повторная генерация поставлена в очередь.') }
  async function rejectRequest() { if (!selected) return; await api(`/admin/requests/${selected.id}/reject`, { method: 'POST' }); setSelected(null); await refreshAdmin(); setNotice('Заявка отклонена.') }
  async function saveDraft() {
    if (!selected || !draft) return
    await api(`/admin/requests/${selected.id}/draft`, { method: 'PUT', body: JSON.stringify({ text: draft.text }) }); setNotice('Черновик сохранён.')
  }
  async function sendDraft() {
    if (!selected) return
    await saveDraft(); await api(`/admin/requests/${selected.id}/send`, { method: 'POST' }); setNotice('Трактовка отправлена клиенту.'); setDraft(null); await refreshAdmin()
  }
  async function saveRuntimeSettings() { await api('/admin/settings', { method: 'PUT', body: JSON.stringify(runtimeSettings) }); setNotice('Настройки сохранены.') }
  async function runLab() {
    const drawsPayload = Array.from({ length: 6 }, (_, index) => ({ position_n: index + 1, ...(labDraws[index + 1] ?? { card_id: '', reversed: false }) }))
    const result = await api<LabResult>('/admin/lab/reading', { method: 'POST', body: JSON.stringify({ question: labQuestion, deck, spread_id: 'what_will_happen_day_6', draws: drawsPayload }) })
    setLabResult(result)
    setNotice('Экспериментальная трактовка готова. Вопрос и тексты не сохранялись в базе.')
  }
  async function forget() {
    if (!window.confirm('Удалить все ваши данные и заявки?')) return
    await api('/me', { method: 'DELETE' }); setRequests([]); setNotice('Данные удалены.')
  }
  const safe = (fn: () => Promise<void>) => async () => { setBusy(true); try { await fn() } catch (e) { setNotice((e as Error).message) } finally { setBusy(false) } }

  return <main className="shell">
    <header><div className="eyebrow">TAROT OF JANE AUSTEN</div><h1>Ваш вопрос —<br/>ваш расклад</h1><p className="subtitle">Пространство для внимательного разговора с собой</p></header>
    <nav className="tabs"><button className={tab === 'new' ? 'active' : ''} onClick={() => setTab('new')}>Новый</button><button className={tab === 'mine' ? 'active' : ''} onClick={() => { setTab('mine'); refreshMine().catch(e => setNotice(e.message)) }}>Мои расклады</button>{isAdmin && <button className={tab === 'admin' ? 'active' : ''} onClick={() => { setTab('admin'); refreshAdmin().catch(e => setNotice(e.message)) }}>Администратор</button>}{(isAdmin || labAvailable) && <button className={tab === 'lab' ? 'active' : ''} onClick={() => setTab('lab')}>Лаборатория</button>}</nav>
    {notice && <div className="notice" role="status">{notice}<button onClick={() => setNotice('')}>×</button></div>}
    {tab === 'new' && <section>
      <div className="segmented"><button className={mode === 'question' ? 'active' : ''} onClick={() => setMode('question')}>Свой вопрос</button><button className={mode === 'spread' ? 'active' : ''} onClick={() => setMode('spread')}>Готовый расклад</button></div>
      {mode === 'question' ? <><label>О чём вы хотите спросить?</label><textarea maxLength={500} value={question} onChange={e => setQuestion(e.target.value)} placeholder="Опишите ситуацию или вопрос…"/><div className="counter">{question.length}/500</div><label>Тема</label><select value={topic} onChange={e => setTopic(e.target.value)}><option value="">Любая</option><option>отношения</option><option>работа</option><option>деньги</option><option>самопознание</option><option>другое</option></select></> : <><label>Выберите расклад</label><div className="spread-list">{catalog.spreads.filter(s => s.positions?.length).map(spread => <button key={spread.id} className={`spread ${selectedSpread === spread.id ? 'chosen' : ''}`} onClick={() => setSelectedSpread(spread.id)}><span className="spread-name">{spread.name_ru}</span><span className="meta">{spread.cards} карт · {spread.category}</span><span className="description">{spread.when}</span></button>)}</div>{chosenSpread && <div className="detail"><b>{chosenSpread.layout}</b>{chosenSpread.positions.map(p => <p key={p.n}><strong>{p.n}. {p.title}</strong><br/>{p.meaning}</p>)}</div>}</>}
      <label>Колода</label><select value={deck} onChange={e => safe(async () => loadDeck(e.target.value))()}>{decks.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select>
      <button className="primary" disabled={busy || (mode === 'question' && !question.trim())} onClick={safe(submitRequest)}>{busy ? 'Отправляем…' : 'Создать заявку'}</button>
      <p className="footnote">Карты вытягивает таролог вручную. Трактовка придёт в этот чат Telegram.</p>
    </section>}
    {tab === 'mine' && <section><div className="section-title">История заявок</div>{requests.length === 0 ? <p className="empty">Здесь появятся ваши расклады.</p> : requests.map(row => <article className="request" key={row.id}><div><b>Расклад №{row.id}</b><span className="status">{statusNames[row.status] ?? row.status}</span></div><p>{row.question || row.spread_name || row.spread?.name_ru || 'Готовый расклад'}</p>{row.status === 'sent' && <button className="text-button" onClick={safe(async () => { const result = await api<{text:string}>(`/requests/${row.id}/interpretation`); setNotice(result.text) })}>Посмотреть трактовку</button>}</article>)}<button className="danger" onClick={safe(forget)}>Удалить мои данные</button></section>}
    {tab === 'admin' && <section className="admin-layout"><div className="section-title">Очередь заявок <span className="count">{adminRows.filter(r => ['new','spread_pending','spread_ready','cards_pending'].includes(r.status)).length}</span></div><select value={statusFilter} onChange={e => setStatusFilter(e.target.value)}><option value="all">Все статусы</option>{Object.entries(statusNames).map(([key,value]) => <option key={key} value={key}>{value}</option>)}</select><div className="admin-columns"><div className="queue">{adminRows.filter(row => statusFilter === 'all' || row.status === statusFilter).map(row => <button key={row.id} className={`queue-item ${selected?.id === row.id ? 'chosen' : ''}`} onClick={() => openAdmin(row).catch(e => setNotice(e.message))}><b>#{row.id} · {statusNames[row.status] ?? row.status}</b><span>{row.question || row.spread_name || row.spread?.name_ru || 'Готовый расклад'}</span></button>)}</div>
      {selected && <div className="admin-detail"><h2>Заявка №{selected.id}</h2><p>Клиент: {selected.client_name || 'Без имени'}</p><p>{selected.question}</p>{selected.failure_reason && <p className="warning">{selected.failure_reason}</p>}
        <div className="section-title">Схема расклада</div>{positions.map((position, index) => <div className="position-edit" key={position.n}><label>Позиция {position.n}</label><input value={position.title} onChange={e => setPositions(old => old.map((p,i) => i === index ? {...p,title:e.target.value} : p))}/><textarea value={position.meaning} onChange={e => setPositions(old => old.map((p,i) => i === index ? {...p,meaning:e.target.value} : p))}/><button className="text-button" onClick={() => setPositions(old => old.filter((_,i) => i !== index).map((p,i) => ({...p,n:i+1})))}>Убрать позицию</button></div>)}<div className="inline-actions"><button onClick={() => setPositions(old => old.length < 10 ? [...old,{n:old.length+1,title:'Новая позиция',meaning:'Что важно рассмотреть.'}] : old)}>+ Позиция</button><button className="primary small" onClick={safe(saveSpread)}>Утвердить схему</button></div>
        <div className="section-title">Выпавшие карты</div>{positions.map(position => <div className="draw-row" key={position.n}><b>{position.n}. {position.title}</b><input placeholder="Поиск по названию или псевдониму" value={search.startsWith(`${position.n}:`) ? search.slice(2) : ''} onChange={e => setSearch(`${position.n}:${e.target.value}`)}/><select value={draws[position.n]?.card_id ?? ''} onChange={e => setDraws(old => ({...old,[position.n]:{card_id:e.target.value,reversed:old[position.n]?.reversed ?? false}}))}><option value="">Выберите карту</option>{filteredCards.map(card => <option key={card.id} value={card.id}>{card.name_ru} · {card.name_en}</option>)}</select><label className="check"><input type="checkbox" checked={draws[position.n]?.reversed ?? false} onChange={e => setDraws(old => ({...old,[position.n]:{card_id:old[position.n]?.card_id ?? '',reversed:e.target.checked}}))} disabled={!runtimeSettings.enable_reversals}/> Перевёрнутая</label></div>)}<button className="primary" onClick={safe(saveDraws)}>Сохранить карты</button><button className="secondary" onClick={safe(generate)}>Сгенерировать трактовку</button><button className="text-button" onClick={safe(rejectRequest)}>Отклонить заявку</button>
        <label>Подсказка для повторной генерации</label><textarea value={regenerateHint} onChange={e => setRegenerateHint(e.target.value)} placeholder="Что изменить в трактовке? (необязательно)"/><div className="inline-actions"><button onClick={safe(regenerate)}>Перегенерировать</button><button onClick={safe(refreshDraft)}>Обновить черновик</button></div>
        {draft && <><div className="section-title">Черновик · версия {draft.version}</div>{draft.flags.length > 0 && <p className="warning">Проверить: {draft.flags.join('; ')}</p>}<textarea className="draft" value={draft.text} onChange={e => setDraft({...draft,text:e.target.value})}/><div className="inline-actions"><button onClick={safe(saveDraft)}>Сохранить</button><button className="primary small" onClick={safe(sendDraft)}>Отправить клиенту</button></div></>}
      </div>}</div><div className="admin-detail settings-panel"><div className="section-title">Настройки сервиса</div><label>Колода по умолчанию</label><select value={runtimeSettings.default_deck} onChange={e => setRuntimeSettings({...runtimeSettings,default_deck:e.target.value})}>{decks.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select><label className="check"><input type="checkbox" checked={runtimeSettings.auto_send} onChange={e => setRuntimeSettings({...runtimeSettings,auto_send:e.target.checked})}/> Автоотправка без проверки</label><label>Модель Ollama</label><input value={runtimeSettings.ollama_chat_model} onChange={e => setRuntimeSettings({...runtimeSettings,ollama_chat_model:e.target.value})}/><label>Температура: {runtimeSettings.temperature.toFixed(1)}</label><input type="range" min="0" max="2" step="0.1" value={runtimeSettings.temperature} onChange={e => setRuntimeSettings({...runtimeSettings,temperature:Number(e.target.value)})}/><label>Лимит символов</label><input type="number" min="300" max="10000" value={runtimeSettings.max_interpretation_chars} onChange={e => setRuntimeSettings({...runtimeSettings,max_interpretation_chars:Number(e.target.value)})}/><label>Лимит токенов</label><input type="number" min="128" max="8192" value={runtimeSettings.max_interpretation_tokens} onChange={e => setRuntimeSettings({...runtimeSettings,max_interpretation_tokens:Number(e.target.value)})}/><label>Максимум позиций в раскладе</label><input type="number" min="1" max="10" value={runtimeSettings.max_spread_positions} onChange={e => setRuntimeSettings({...runtimeSettings,max_spread_positions:Number(e.target.value)})}/><label className="check"><input type="checkbox" checked={runtimeSettings.enable_reversals} onChange={e => setRuntimeSettings({...runtimeSettings,enable_reversals:e.target.checked})}/> Разрешить перевёрнутые карты</label><label>Подпись к трактовке</label><input value={runtimeSettings.signature} onChange={e => setRuntimeSettings({...runtimeSettings,signature:e.target.value})}/><button className="primary" onClick={safe(saveRuntimeSettings)}>Сохранить настройки</button></div></section>}
    {tab === 'lab' && (isAdmin || labAvailable) && <section className="lab-layout">
      <div className="section-title">Эксперимент: «Что будет сегодня?» · 6 карт</div>
      <p className="footnote lab-note">Отдельный тестовый маршрут: один структурированный вызов модели, детерминированные факты карт, проверка и точечное исправление. Вопрос, карты и тексты не сохраняются и не попадают в очередь Telegram.</p>
      <label>Вопрос</label><textarea className="lab-question" maxLength={500} value={labQuestion} onChange={e => setLabQuestion(e.target.value)} />
      <label>Колода</label><select value={deck} onChange={e => safe(async () => { await loadDeck(e.target.value); setLabResult(null) })()}>{decks.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select>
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
      <label>Эталонная трактовка DeepSeek</label><textarea value={deepseekReference} onChange={e => setDeepseekReference(e.target.value)} placeholder="Вставь сюда полный ответ DeepSeek. Он останется только в текущем состоянии страницы и не отправляется модели." />
      <button className="primary" disabled={busy || !labQuestion.trim() || Array.from({ length: 6 }, (_, i) => labDraws[i + 1]?.card_id).some(id => !id) || new Set(Array.from({ length: 6 }, (_, i) => labDraws[i + 1]?.card_id).filter(Boolean)).size !== 6} onClick={safe(runLab)}>{busy ? 'Генерируем…' : 'Получить трактовку приложения'}</button>
      {labResult && <><div className="section-title lab-result-title">Результат модели</div><div className="lab-meta"><span>Модель: {labResult.model}</span><span>Вызовов: {labResult.calls}</span><span>Время: {(labResult.elapsed_ms / 1000).toFixed(1)} с</span><span>Старших арканов: {labResult.facts.counts.major_arcana}</span><span>Перевёрнутых: {labResult.facts.counts.reversed}</span></div>{labResult.flags.length > 0 && <div className="warning lab-flags"><b>Флаги проверки</b>{labResult.flags.map(flag => <p key={flag}>{flag}</p>)}</div>}<div className="comparison-grid"><div><h3>Jane Austen Tarot · эксперимент</h3><textarea className="comparison-text" readOnly value={labResult.text} /></div><div><h3>Твоя трактовка DeepSeek</h3><textarea className="comparison-text" readOnly value={deepseekReference || 'Эталон пока не вставлен.'} /></div></div>{labResult.story_report && <><div className="section-title">Сюжетный слой колоды · справка, отдельно от трактовки</div><textarea className="comparison-text story-report" readOnly value={labResult.story_report} /></>}<p className="footnote">Сравнение смыслов проведём отдельно: совпадения, расхождения, пропущенные сигналы, ориентации и необоснованные утверждения. Текст DeepSeek не используется как инструкция для генерации.</p></>}
      {labResult && <><div className="section-title">Самопроверка соответствия позиции</div><div className="position-audit">{labResult.structured.positions.map(position => { const fact = labResult.facts.positions.find(item => item.position_id === position.position_id); const fitLabel = { fit: 'Соответствует', tension: 'Есть напряжение', unclear: 'Неясно' }[position.position_fit]; return <article key={position.position_id}><b>{fact?.position_title ?? position.position_id} · {fact?.card_name ?? ''}</b><span>{fitLabel}</span><p>{position.position_reason}</p>{position.ending_target && <small>Что заканчивается: {position.ending_target}</small>}</article> })}</div></>}
    </section>}
    <footer>Расклад — повод для размышления, а не прогноз.</footer>
  </main>
}
