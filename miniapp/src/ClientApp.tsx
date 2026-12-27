import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import spreadsRaw from '../../data/spreads.jsonl?raw'

type Spread = {
  id: string
  name_ru: string
  category: string
  cards: number
  when: string
  selectable?: boolean
  timeframe_required?: boolean
}

type ClientRequest = {
  id: number
  status_label: string
  status_message: string
  can_view_interpretation: boolean
  question: string
  spread_name?: string
  created_at: string
}

type MemoryState = {
  enabled: boolean
  items: {
    date: string
    spread: string
    topic: string
    cards: { card_id: string; card_name: string; orientation: 'upright' | 'reversed' }[]
    feedback: string
  }[]
}

type CreatedRequest = {
  id: number
  status_label: string
  status_message: string
  duplicate?: boolean
}

const DECK_ID = 'jane_austen'
const spreads = spreadsRaw.trim().split('\n').map((line) => JSON.parse(line) as Spread).filter((spread) => spread.selectable !== false)
const topics = ['отношения', 'работа', 'деньги', 'самопознание', 'другое']
const configuredApi = import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
const apiMode = Boolean(configuredApi) || !window.location.hostname.endsWith('github.io')
const API = configuredApi
  ? `${configuredApi}/api`
  : window.location.hostname.endsWith('github.io')
    ? 'http://127.0.0.1:8000/api'
    : '/api'

const memoryFeedbackNames: Record<string, string> = {
  matched: 'совпало',
  partially: 'частично совпало',
  not_matched: 'не совпало',
  not_provided: 'не оценено',
}

function renderReadingText(value: string) {
  return value.split('\n').map((line, lineIndex, lines) => (
    <span key={lineIndex}>
      {line.split(/(\*\*.+?\*\*)/g).map((part, partIndex) =>
        part.startsWith('**') && part.endsWith('**') && part.length > 4
          ? <strong key={partIndex}>{part.slice(2, -2)}</strong>
          : part,
      )}
      {lineIndex < lines.length - 1 ? <br /> : null}
    </span>
  ))
}

function formatDate(value: string) {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return 'Дата уточняется'
  return new Intl.DateTimeFormat('ru-RU', {
    day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit',
  }).format(date)
}

function statusTone(label: string) {
  if (/отправлена/i.test(label)) return 'sent'
  if (/помощь|остановлена/i.test(label)) return 'attention'
  if (/личное рассмотрение/i.test(label)) return 'private'
  return 'pending'
}

export default function ClientApp() {
  const tg = window.Telegram?.WebApp
  const initData = tg?.initData ?? ''
  const [view, setView] = useState<'new' | 'mine' | 'memory'>('new')
  const [mode, setMode] = useState<'question' | 'spread'>('question')
  const [question, setQuestion] = useState('')
  const [topic, setTopic] = useState('')
  const [spreadId, setSpreadId] = useState(spreads[0]?.id ?? '')
  const [timeframe, setTimeframe] = useState('')
  const [search, setSearch] = useState('')
  const [notice, setNotice] = useState(() => apiMode && !initData ? 'Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.' : '')
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [isLoadingRequests, setIsLoadingRequests] = useState(false)
  const [requests, setRequests] = useState<ClientRequest[]>([])
  const [selectedRequestId, setSelectedRequestId] = useState<number | null>(null)
  const [readingText, setReadingText] = useState('')
  const [isLoadingReading, setIsLoadingReading] = useState(false)
  const [memory, setMemory] = useState<MemoryState>({ enabled: true, items: [] })
  const [isLoadingMemory, setIsLoadingMemory] = useState(false)
  const [isSavingMemory, setIsSavingMemory] = useState(false)
  const requestsInFlight = useRef(false)

  const api = useCallback(async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
    if (!initData) throw new Error('Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.')
    let response: Response
    try {
      response = await fetch(`${API}${path}`, {
        ...init,
        headers: {
          'Content-Type': 'application/json',
          'X-Telegram-Init-Data': initData,
          ...init.headers,
        },
      })
    } catch {
      throw new Error(API.includes('127.0.0.1')
        ? 'Не удалось связаться с MacBook. Для доступа с телефона настройте приватный HTTPS-адрес backend через Tailscale.'
        : 'Не удалось связаться с сервисом. Проверьте соединение и попробуйте ещё раз.')
    }
    if (!response.ok) {
      const body = await response.json().catch(() => ({})) as { detail?: string }
      const errorCode = response.headers.get('X-Client-Error-Code') ?? undefined
      const retryAfter = Number(response.headers.get('Retry-After') ?? 0) || undefined
      if (response.status === 429 && errorCode === 'active_jobs') {
        throw new Error('У вас уже есть заявки в обработке. Дождитесь их завершения и попробуйте снова.')
      }
      if (response.status === 429) {
        throw new Error(`Вы отправили несколько заявок подряд. ${retryAfter ? `Подождите около ${retryAfter} сек. ` : 'Подождите немного. '}Попробуйте снова.`)
      }
      if (response.status === 503) {
        throw new Error(`Сейчас очередь занята. ${retryAfter ? `Повторите попытку примерно через ${retryAfter} сек. ` : ''}Попробуйте отправить заявку чуть позже.`)
      }
      const safeMessages: Record<number, string> = {
        401: 'Сеанс Telegram не подтверждён. Закройте приложение и откройте его заново через бота.',
        403: 'У этой учётной записи пока нет доступа к заявкам. Напишите ведущему.',
        404: 'Запись пока недоступна. Обновите список через несколько секунд.',
        409: 'Состояние заявки изменилось. Обновите список и повторите действие.',
        422: body.detail ?? 'Проверьте заполненные поля.',
      }
      throw new Error(safeMessages[response.status] ?? 'Не удалось выполнить действие. Попробуйте позже.')
    }
    return response.status === 204 ? undefined as T : response.json()
  }, [initData])

  const loadRequests = useCallback(async (quiet = false) => {
    if (requestsInFlight.current) return
    requestsInFlight.current = true
    if (!quiet) setIsLoadingRequests(true)
    try {
      const rows = await api<ClientRequest[]>('/requests')
      setRequests(rows)
    } catch (error) {
      if (!quiet) setNotice((error as Error).message)
    } finally {
      requestsInFlight.current = false
      if (!quiet) setIsLoadingRequests(false)
    }
  }, [api])

  const loadMemory = useCallback(async () => {
    setIsLoadingMemory(true)
    try {
      setMemory(await api<MemoryState>('/me/memory'))
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsLoadingMemory(false)
    }
  }, [api])

  useEffect(() => {
    tg?.ready()
    tg?.expand()
  }, [tg])

  useEffect(() => {
    if (view !== 'mine' || !initData) return
    let cancelled = false
    const poll = async () => {
      if (cancelled || requestsInFlight.current) return
      await loadRequests(true)
    }
    const timer = window.setInterval(() => { void poll() }, 4000)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [view, initData, loadRequests])

  const visibleSpreads = useMemo(() => {
    const query = search.trim().toLocaleLowerCase('ru')
    return spreads.filter((spread) =>
      !query || `${spread.name_ru} ${spread.category} ${spread.when}`.toLocaleLowerCase('ru').includes(query),
    )
  }, [search])

  const selectedSpread = spreads.find((spread) => spread.id === spreadId)
  const missingTimeframe = mode === 'spread' && Boolean(selectedSpread?.timeframe_required) && !timeframe.trim()

  async function submit() {
    if (isSubmitting) return
    if (!apiMode) {
      if (!tg?.sendData) {
        setNotice('Откройте форму из чата с ботом через кнопку «Новый расклад».')
        return
      }
      if (mode === 'question' && !question.trim()) {
        setNotice('Напишите вопрос, чтобы ведущий мог подобрать подходящую схему.')
        return
      }
      if (mode === 'spread' && !spreadId) {
        setNotice('Выберите схему расклада.')
        return
      }
      const selectedSpread = spreads.find((spread) => spread.id === spreadId)
      if (mode === 'spread' && selectedSpread?.timeframe_required && !timeframe.trim()) {
        setNotice('Для этого расклада обязательно укажите срок.')
        return
      }
      try {
        setIsSubmitting(true)
        tg.sendData(JSON.stringify({
          type: 'new_request',
          question: question.trim(),
          topic: topic || null,
          spread_id: mode === 'spread' ? spreadId : null,
          deck: DECK_ID,
          timeframe: mode === 'spread' && timeframe.trim() ? timeframe.trim() : null,
        }))
      } catch {
        setIsSubmitting(false)
        setNotice('Не удалось передать заявку в Telegram. Проверьте соединение и попробуйте ещё раз.')
      }
      return
    }
    if (!initData) {
      setNotice('Откройте приложение через кнопку бота в Telegram, чтобы подтвердить ваш аккаунт.')
      return
    }
    if (mode === 'question' && !question.trim()) {
      setNotice('Напишите вопрос, чтобы ведущий мог подобрать подходящую схему.')
      return
    }
    if (mode === 'spread' && !spreadId) {
      setNotice('Выберите схему расклада.')
      return
    }
    const selectedSpread = spreads.find((spread) => spread.id === spreadId)
    if (mode === 'spread' && selectedSpread?.timeframe_required && !timeframe.trim()) {
      setNotice('Для этого расклада обязательно укажите срок.')
      return
    }
    setIsSubmitting(true)
    setNotice('')
    try {
      const result = await api<CreatedRequest>('/requests', {
        method: 'POST',
        body: JSON.stringify({
          question: question.trim(),
          topic: topic || null,
          spread_id: mode === 'spread' ? spreadId : null,
          deck: DECK_ID,
          timeframe: mode === 'spread' && timeframe.trim() ? timeframe.trim() : null,
        }),
      })
      setQuestion('')
      setSelectedRequestId(result.id)
      setReadingText('')
      setNotice(result.duplicate
        ? `Заявка №${result.id} уже существует. ${result.status_message}`
        : `Заявка №${result.id} принята. ${result.status_message}`)
      await loadRequests(true)
      setView('mine')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSubmitting(false)
    }
  }

  async function openReading(request: ClientRequest) {
    setSelectedRequestId(request.id)
    setReadingText('')
    if (!request.can_view_interpretation) return
    setIsLoadingReading(true)
    try {
      const result = await api<{ text: string }>(`/requests/${request.id}/interpretation`)
      setReadingText(result.text)
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsLoadingReading(false)
    }
  }

  async function toggleMemory() {
    setIsSavingMemory(true)
    try {
      setMemory(await api<MemoryState>('/me/memory', {
        method: 'PUT',
        body: JSON.stringify({ enabled: !memory.enabled }),
      }))
      setNotice(memory.enabled
        ? 'Персональная память выключена. Сохранённые записи не удалены.'
        : 'Персональная память включена для будущих обычных раскладов.')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSavingMemory(false)
    }
  }

  async function clearMemory() {
    if (!window.confirm('Очистить сохранённую персональную память? Заявки и отправленные трактовки останутся в истории.')) return
    setIsSavingMemory(true)
    try {
      const result = await api<{ enabled: boolean; items: MemoryState['items'] }>('/me/memory', { method: 'DELETE' })
      setMemory({ enabled: result.enabled, items: result.items })
      setNotice('Персональная память очищена. История заявок не затронута.')
    } catch (error) {
      setNotice((error as Error).message)
    } finally {
      setIsSavingMemory(false)
    }
  }

  return (
    <main className="client-shell">
      <header className="client-header">
        <div className="client-brandline"><div className="client-mark">J · A</div><div className="client-kicker">JANE AUSTEN TAROT <span>·</span> PRIVATE READING</div></div>
        <img className="client-deck-art" src="./jat-card-triptych.svg" alt="Три орнаментальные карты Таро в чёрном, золотом и фиолетовом цвете" />
        <h1>Таро Джейн Остин</h1>
        <p className="client-header-caption">Ваш вопрос. Три карты. Новый взгляд.</p>
      </header>

      {apiMode && <nav className="client-nav" aria-label="Разделы приложения">
        <button type="button" className={view === 'new' ? 'active' : ''} aria-current={view === 'new' ? 'page' : undefined} onClick={() => { setView('new'); setNotice('') }}>Новая заявка</button>
        <button type="button" className={view === 'mine' ? 'active' : ''} aria-current={view === 'mine' ? 'page' : undefined} onClick={() => { setView('mine'); setNotice(''); void loadRequests() }}>Мои расклады <span>{requests.length || ''}</span></button>
        <button type="button" className={view === 'memory' ? 'active' : ''} aria-current={view === 'memory' ? 'page' : undefined} onClick={() => { setView('memory'); setNotice(''); void loadMemory() }}>Память</button>
      </nav>}

      {notice && <div className="client-notice" role="status">{notice}<button type="button" aria-label="Скрыть сообщение" onClick={() => setNotice('')}>×</button></div>}

      {view === 'new' && <section className="client-form">
        <div className="client-step"><span>01</span><div><b>С чего начнём?</b><small>Выберите удобный формат</small></div></div>
        <div className="client-mode">
          <button type="button" aria-pressed={mode === 'question'} className={mode === 'question' ? 'selected' : ''} onClick={() => { setMode('question'); setNotice('') }}>
            <span className="mode-icon">✎</span><b>Мой вопрос</b><small>Подберём расклад под ситуацию</small>
          </button>
          <button type="button" aria-pressed={mode === 'spread'} className={mode === 'spread' ? 'selected' : ''} onClick={() => { setMode('spread'); setNotice('') }}>
            <span className="mode-icon">♧</span><b>Готовый расклад</b><small>Выберу схему самостоятельно</small>
          </button>
        </div>

        <div className="client-step"><span>02</span><div><b>{mode === 'question' ? 'О чём вы хотите спросить?' : 'Какую историю исследуем?'}</b><small>Можно написать коротко — важна суть</small></div></div>
        <label className="client-label" htmlFor="question">Ваш вопрос <i>{mode === 'spread' ? 'необязательно' : 'обязательно'}</i></label>
        <textarea id="question" maxLength={500} value={question} onChange={(event) => { setQuestion(event.target.value); setNotice('') }} placeholder="Например: на что мне стоит обратить внимание в ближайшее время?" />
        <div className="client-counter">{question.length} / 500</div>

        <label className="client-label" htmlFor="topic">Тема</label>
        <select id="topic" value={topic} onChange={(event) => setTopic(event.target.value)}>
          <option value="">Не указывать</option>
          {topics.map((item) => <option key={item} value={item}>{item[0].toUpperCase() + item.slice(1)}</option>)}
        </select>

        {mode === 'spread' && <>
          <div className="client-step spread-step"><span>03</span><div><b>Выберите схему</b><small>От одной карты до глубокого расклада</small></div></div>
          <input className="spread-search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Найти расклад…" aria-label="Поиск расклада" />
          <div className="client-spreads">
            {visibleSpreads.map((spread) => <button type="button" key={spread.id} aria-pressed={spreadId === spread.id} className={`client-spread ${spreadId === spread.id ? 'selected' : ''}`} onClick={() => { setSpreadId(spread.id); setTimeframe(''); setNotice('') }}>
              <span className="spread-cards">{spread.cards} {spread.cards === 1 ? 'карта' : spread.cards < 5 ? 'карты' : 'карт'}</span>
              <b>{spread.name_ru}</b>
              <small>{spread.when}</small>
              <span className="spread-category">{spread.category}</span>
            </button>)}
          </div>
          {visibleSpreads.length === 0 && <div className="client-empty" role="status">Ничего не найдено. Измените запрос или <button type="button" onClick={() => setSearch('')}>очистите поиск</button>.</div>}
          {spreads.find((spread) => spread.id === spreadId)?.timeframe_required && <>
            <label className="client-label" htmlFor="timeframe">На какой срок? <i>обязательно</i></label>
            <input id="timeframe" className="spread-search" maxLength={120} value={timeframe} onChange={(event) => { setTimeframe(event.target.value); setNotice('') }} placeholder="Например: ближайшая неделя" />
          </>}
        </>}

        <div className="client-memory-note"><b>{apiMode ? `Персональная память ${memory.enabled ? 'включена' : 'выключена'}` : 'Персональная память включена по умолчанию'}</b><small>Она может учитывать до пяти последних обычных раскладов и ваши оценки. Личные и кризисные заявки в неё не попадают. {apiMode ? 'Настроить память можно в отдельном разделе.' : 'Настроить её можно командами /memory, /memory_off и /memory_on в чате с ботом.'}</small></div>
        <button className="client-submit" type="button" onClick={submit} disabled={isSubmitting || (apiMode && !initData) || (!apiMode && !tg?.sendData) || (mode === 'question' && !question.trim()) || (mode === 'spread' && !spreadId) || missingTimeframe} aria-busy={isSubmitting}>
          {isSubmitting ? 'Отправляем заявку…' : 'Отправить заявку'} <span>→</span>
        </button>
        <div className="client-privacy">
          <p>{apiMode ? 'После отправки вы останетесь в приложении: здесь можно следить за статусом и открыть готовую трактовку. Ведущий проверяет её перед отправкой.' : 'После отправки Telegram закроет форму. Бот пришлёт номер заявки и текущий этап; статус можно запросить командой /status. Готовая трактовка придёт в этот чат.'}</p>
          <details className="client-data-note">
            <summary>Как обрабатываются данные</summary>
            <p>Вопрос передаётся из Telegram Mini App на backend: в обычном режиме — через служебное сообщение Telegram боту, а при включённом приватном API — по HTTPS с проверкой Telegram initData. Заявка сохраняется в локальной базе на компьютере ведущего и используется локальной моделью Ollama для подбора схемы и подготовки трактовки. Заявки хранятся в течение срока, заданного настройками сервиса (по умолчанию 180 дней), или до удаления командой /forget. Текст вопроса не включается в краткую персональную память: для обычных заявок в ней могут использоваться только дата, тема, схема, карты, ориентации и ваши оценки. Заявки, отмеченные как личные или кризисные, полностью исключаются из этой памяти. Доступ к заявкам имеют владелец сервиса и администраторы, указанные в настройках. Telegram-уведомления администраторам содержат только номер заявки и отметку о приоритете.</p>
          </details>
        </div>
      </section>}

      {view === 'mine' && <section className="client-form client-history">
        <div className="client-section-heading"><div><span className="client-kicker">YOUR READINGS</span><h2>Мои расклады</h2></div><button type="button" className="client-refresh" onClick={() => void loadRequests()} disabled={isLoadingRequests}>{isLoadingRequests ? 'Обновляем…' : 'Обновить'}</button></div>
        <p className="client-section-note">Статусы обновляются автоматически, пока этот раздел открыт.</p>
        {isLoadingRequests && requests.length === 0 && <p className="client-empty">Загружаем историю…</p>}
        {!isLoadingRequests && requests.length === 0 && <p className="client-empty">Пока здесь пусто. Первая заявка появится после отправки вопроса.</p>}
        <div className="client-request-list">
          {requests.map((request) => <article className={`client-request ${selectedRequestId === request.id ? 'chosen' : ''}`} key={request.id}>
            <button type="button" className="client-request-main" onClick={() => { setSelectedRequestId(request.id); setReadingText('') }} aria-pressed={selectedRequestId === request.id}>
              <span className={`client-status ${statusTone(request.status_label)}`}>{request.status_label}</span>
              <b>{request.question || request.spread_name || 'Готовый расклад'}</b>
              <small>Заявка №{request.id} · {formatDate(request.created_at)}</small>
              <span className="client-request-message">{request.status_message}</span>
            </button>
            {request.can_view_interpretation && <button type="button" className="client-reading-link" onClick={() => void openReading(request)}>{selectedRequestId === request.id && readingText ? 'Обновить текст' : 'Открыть трактовку'} <span>→</span></button>}
            {selectedRequestId === request.id && request.can_view_interpretation && <div className="client-reading">
              {isLoadingReading ? <p className="client-empty">Открываем трактовку…</p> : readingText ? <div className="client-reading-text">{renderReadingText(readingText)}</div> : <p className="client-empty">Нажмите «Открыть трактовку», чтобы прочитать результат.</p>}
            </div>}
          </article>)}
        </div>
        <button type="button" className="client-submit" onClick={() => { setView('new'); setNotice('') }}>Новая заявка <span>→</span></button>
      </section>}

      {view === 'memory' && <section className="client-form client-history">
        <div className="client-section-heading"><div><span className="client-kicker">PERSONAL CONTEXT</span><h2>Персональная память</h2></div></div>
        <p className="client-section-note">В памяти хранятся только дата, тема, схема, карты, ориентации и ваша оценка. Тексты вопросов и трактовок не добавляются.</p>
        <div className="client-memory-state"><span className={`memory-indicator ${memory.enabled ? 'on' : 'off'}`} /> <b>{memory.enabled ? 'Память включена' : 'Память выключена'}</b><small>{memory.enabled ? 'Новые обычные расклады могут дополнять её.' : 'Сохранённые записи остаются, но не передаются модели.'}</small></div>
        <div className="client-memory-actions">
          <button type="button" className="client-refresh" onClick={toggleMemory} disabled={isSavingMemory || isLoadingMemory}>{memory.enabled ? 'Отключить память' : 'Включить память'}</button>
          <button type="button" className="client-clear" onClick={clearMemory} disabled={isSavingMemory || isLoadingMemory || memory.items.length === 0}>Очистить записи</button>
        </div>
        <h3 className="client-subheading">Что сохранено</h3>
        {isLoadingMemory && <p className="client-empty">Загружаем память…</p>}
        {!isLoadingMemory && memory.items.length === 0 && <p className="client-empty">Пока нет сохранённых раскладов.</p>}
        {memory.items.map((item, index) => <article className="client-memory-item" key={`${item.date}-${index}`}>
          <b>{item.spread}</b><small>{item.date} · {item.topic || 'Тема не указана'}</small>
          <p>{item.cards.map((card) => `${card.card_name}${card.orientation === 'reversed' ? ' · перевёрнутая' : ''}`).join(' / ')}</p>
          <small>Ваша оценка: {memoryFeedbackNames[item.feedback] ?? 'не оценено'}</small>
        </article>)}
      </section>}

      <footer className="client-footer">JANE AUSTEN TAROT <span>·</span> A PRIVATE LITTLE RITUAL</footer>
    </main>
  )
}
