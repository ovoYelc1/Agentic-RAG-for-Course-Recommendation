<script setup>
import { computed, nextTick, ref } from 'vue'

const sessionId = sessionStorage.getItem('itcloud-mvp-session') || crypto.randomUUID()
sessionStorage.setItem('itcloud-mvp-session', sessionId)
const messages = ref([
  {
    role: 'assistant',
    content: '你好，我是 ITCloud AI 客服。你可以问我适合你的课程、预算和学习方向。',
  },
])
const input = ref('')
const loading = ref(false)
const error = ref('')
const messagesEl = ref(null)
const suggestions = [
  '推荐 200 元以内的 Python 入门课程',
  '我想学习前端，有适合初学者的课程吗？',
  'Redis 和 RabbitMQ 哪个更适合后端入门？',
]

const canSend = computed(() => input.value.trim().length > 0 && !loading.value)

async function scrollBottom() {
  await nextTick()
  if (messagesEl.value) messagesEl.value.scrollTop = messagesEl.value.scrollHeight
}

function chooseSuggestion(value) {
  input.value = value
  send()
}

async function send() {
  if (!canSend.value) return
  const text = input.value.trim()
  input.value = ''
  error.value = ''
  messages.value.push({ role: 'user', content: text })
  messages.value.push({ role: 'assistant', content: '', courses: [], pending: true })
  loading.value = true
  await scrollBottom()
  try {
    const response = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, session_id: sessionId }),
    })
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}))
      throw new Error(detail.detail || `请求失败（${response.status}）`)
    }
    const current = messages.value[messages.value.length - 1]
    if (!response.body) throw new Error('浏览器无法读取流式响应')

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let completed = false
    let pendingCourses = []
    const handleFrame = (frame) => {
      const data = frame
        .split(/\r?\n/)
        .filter((line) => line.startsWith('data:'))
        .map((line) => line.slice(5).trimStart())
        .join('\n')
      if (!data) return

      const event = JSON.parse(data)
      if (event.type === 'courses') pendingCourses = event.data || []
      if (event.type === 'chunk') {
        current.content += event.data || ''
        current.pending = false
        scrollBottom()
      }
      if (event.type === 'done') {
        current.courses = pendingCourses
        current.pending = false
        completed = true
      }
      if (event.type === 'error') throw new Error(event.data || '服务暂时不可用')
    }

    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop() || ''
      frames.forEach(handleFrame)
      if (done) break
    }
    if (buffer.trim()) handleFrame(buffer)
    if (!completed) throw new Error('流式响应意外结束，请重试')
  } catch (err) {
    const current = messages.value[messages.value.length - 1]
    if (current?.role === 'assistant' && current.pending) {
      if (current.content) current.pending = false
      else messages.value.pop()
    }
    error.value = err.message || '服务暂时不可用'
  } finally {
    loading.value = false
    await scrollBottom()
  }
}
</script>

<template>
  <main class="shell">
    <section class="app">
      <header class="topbar">
        <div class="brand">
          <div class="brand-mark">AI</div>
          <div>
            <strong>ITCloud 客服</strong>
            <span>课程智能推荐</span>
          </div>
        </div>
        <div class="signals">
          <span><i class="dot green" />RAG</span>
          <span><i class="dot blue" />Redis</span>
          <span><i class="dot amber" />MQ</span>
        </div>
      </header>

      <section ref="messagesEl" class="conversation">
        <div v-for="(message, index) in messages" :key="index" class="message-row" :class="message.role">
          <div class="avatar">{{ message.role === 'assistant' ? 'AI' : '我' }}</div>
          <div class="bubble-wrap">
            <div class="bubble">
              <span v-if="message.pending" class="typing"><b /><b /><b /></span>
              <span v-else>{{ message.content }}</span>
            </div>
            <div v-if="message.courses?.length" class="course-grid">
              <article v-for="course in message.courses" :key="course.course_id" class="course-card">
                <div class="course-top">
                  <span class="category">{{ course.category }}</span>
                  <strong>¥{{ Number(course.price).toFixed(0) }}</strong>
                </div>
                <h3>{{ course.title }}</h3>
                <p>{{ course.description }}</p>
                <footer>
                  <span>{{ course.level }}</span>
                  <small>RAG 匹配</small>
                </footer>
              </article>
            </div>
          </div>
        </div>
        <div v-if="error" class="error">{{ error }}</div>
      </section>

      <section class="composer">
        <div class="suggestions">
          <button v-for="suggestion in suggestions" :key="suggestion" @click="chooseSuggestion(suggestion)">
            {{ suggestion }}
          </button>
        </div>
        <form @submit.prevent="send">
          <input v-model="input" maxlength="500" placeholder="描述你想学习的方向、难度或预算..." />
          <button class="send" :disabled="!canSend" aria-label="发送">↑</button>
        </form>
        <p class="hint">课程数据来自 MySQL，检索由 Chroma RAG 完成</p>
      </section>
    </section>
  </main>
</template>
