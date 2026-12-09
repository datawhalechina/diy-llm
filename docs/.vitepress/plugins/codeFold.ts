import type MarkdownIt from 'markdown-it'

export interface CodeFoldOptions {
  /** Fold code blocks whose line count strictly exceeds this threshold. Default: 15 */
  threshold?: number
  /** Normalized language identifiers excluded from automatic folding (e.g. ASCII diagrams, Mermaid). */
  ignoreLangs?: string[]
}

const DEFAULT_IGNORE_LANGS = new Set([
  '',
  'text',
  'txt',
  'plain',
  'plaintext',
  'ascii',
  'mermaid',
  'math',
])

const LANG_DISPLAY_NAMES: Record<string, string> = {
  py: 'Python',
  python: 'Python',
  cpp: 'C++',
  'c++': 'C++',
  cxx: 'C++',
  c: 'C',
  cu: 'CUDA',
  cuda: 'CUDA',
  triton: 'Triton',
  sh: 'Shell',
  shell: 'Shell',
  bash: 'Bash',
  zsh: 'Zsh',
  powershell: 'PowerShell',
  ps1: 'PowerShell',
  js: 'JavaScript',
  javascript: 'JavaScript',
  ts: 'TypeScript',
  typescript: 'TypeScript',
  json: 'JSON',
  yaml: 'YAML',
  yml: 'YAML',
  toml: 'TOML',
  md: 'Markdown',
  markdown: 'Markdown',
  sql: 'SQL',
  html: 'HTML',
  css: 'CSS',
  vue: 'Vue',
  rust: 'Rust',
  rs: 'Rust',
  go: 'Go',
  java: 'Java',
  dockerfile: 'Dockerfile',
  docker: 'Docker',
  diff: 'Diff',
}

function escapeHtml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
    .replace(/\{/g, '&#123;')
    .replace(/\}/g, '&#125;')
}

/** Match VitePress's internal extractLang logic so language detection stays consistent. */
function extractLang(info: string): string {
  return info
    .trim()
    .replace(/=(\d*)/, '')
    .replace(/:(no-)?line-numbers({| |$|=\d*).*/, '')
    .replace(/(-vue|{| ).*$/, '')
    .replace(/^vue-html$/, 'template')
    .replace(/^ansi$/, '')
    .toLowerCase()
}

function formatLangLabel(lang: string): string {
  if (!lang) return 'Code'
  return LANG_DISPLAY_NAMES[lang] ?? lang.toUpperCase()
}

function isEnglishPage(env: Record<string, unknown> | undefined): boolean {
  if (!env) return false
  if (env.localeIndex === 'en') return true
  const rel = String(env.relativePath ?? env.path ?? '').replace(/\\/g, '/')
  return /(?:^|\/)en\//.test(rel)
}

/**
 * Check whether the fence token at `idx` is already nested inside a `<details>`,
 * `::: details`, or `::: code-group` container, so we never double-wrap or break tabs.
 */
function isInsideExcludedContainer(tokens: MarkdownIt.Token[], idx: number): boolean {
  let codeGroupDepth = 0
  let detailsContainerDepth = 0
  let rawDetailsDepth = 0

  for (let i = 0; i < idx; i++) {
    const t = tokens[i]
    if (t.type === 'container_code-group_open') {
      codeGroupDepth++
    } else if (t.type === 'container_code-group_close') {
      codeGroupDepth = Math.max(0, codeGroupDepth - 1)
    } else if (t.type === 'container_details_open') {
      detailsContainerDepth++
    } else if (t.type === 'container_details_close') {
      detailsContainerDepth = Math.max(0, detailsContainerDepth - 1)
    } else if (t.type === 'html_block' || t.type === 'html_inline') {
      const opens = (t.content.match(/<details\b[^>]*>/gi) ?? []).length
      const closes = (t.content.match(/<\/details>/gi) ?? []).length
      rawDetailsDepth = Math.max(0, rawDetailsDepth + opens - closes)
    }
  }

  return codeGroupDepth > 0 || detailsContainerDepth > 0 || rawDetailsDepth > 0
}

interface ParsedMeta {
  cleanedInfo: string
  customTitle: string
  forceFold: boolean
  noFold: boolean
  defaultOpen: boolean
}

/**
 * Parse optional per-block directives from the fence info string:
 * - `no-fold` / `nofold`: opt out of automatic folding
 * - `open`: render folded card expanded by default
 * - `fold`: force folding even when under the line threshold
 * - `[Custom Title]`: optional title displayed in the fold header
 */
function parseFoldMeta(rawInfo: string): ParsedMeta {
  const titleMatch = rawInfo.match(/\[([^\]]+)\]/)
  const customTitle = titleMatch ? titleMatch[1].trim() : ''

  // Temporarily mask [...] and {...} so directives inside titles or highlight ranges aren't touched.
  const placeholders: string[] = []
  const masked = rawInfo.replace(/\[[^\]]*\]|\{[^}]*\}/g, (match) => {
    const key = `__VP_MASK_${placeholders.length}__`
    placeholders.push(match)
    return key
  })

  const parts = masked.trim().split(/\s+/).filter(Boolean)
  let forceFold = false
  let noFold = false
  let defaultOpen = false

  const keptParts: string[] = []
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i]
    // Never treat the first token (language identifier) as a directive.
    if (i > 0) {
      const lower = part.toLowerCase()
      if (lower === 'no-fold' || lower === 'nofold') {
        noFold = true
        continue
      }
      if (lower === 'fold') {
        forceFold = true
        continue
      }
      if (lower === 'open') {
        defaultOpen = true
        continue
      }
    }
    keptParts.push(part)
  }

  const cleanedInfo = keptParts
    .join(' ')
    .replace(/__VP_MASK_(\d+)__/g, (_, i) => placeholders[Number(i)])

  return { cleanedInfo, customTitle, forceFold, noFold, defaultOpen }
}

/**
 * VitePress build-time markdown-it plugin that automatically wraps long fenced code
 * blocks in a native `<details class="vp-code-fold">` collapsible container without
 * modifying any source Markdown files.
 */
export function codeFoldPlugin(md: MarkdownIt, userOptions: CodeFoldOptions = {}): void {
  const threshold = userOptions.threshold ?? 15
  const ignoreLangs = userOptions.ignoreLangs
    ? new Set(userOptions.ignoreLangs.map((l) => l.toLowerCase()))
    : DEFAULT_IGNORE_LANGS

  const defaultFence = md.renderer.rules.fence
  if (!defaultFence) return

  md.renderer.rules.fence = (tokens, idx, options, env, self) => {
    const token = tokens[idx]
    const rawInfo = token.info || ''
    const { cleanedInfo, customTitle, forceFold, noFold, defaultOpen } = parseFoldMeta(rawInfo)

    // Strip custom fold directives before VitePress's preWrapperPlugin / Shiki run.
    token.info = cleanedInfo
    const lang = extractLang(cleanedInfo)

    // Render with VitePress's full built-in fence pipeline (Shiki, copy button, line highlights, etc.).
    const rendered = defaultFence(tokens, idx, options, env, self)

    if (noFold || isInsideExcludedContainer(tokens, idx)) {
      return rendered
    }

    // Never fold Mermaid diagrams (they render as SVG charts, not code).
    if (lang === 'mermaid') {
      return rendered
    }

    const trimmedContent = token.content.replace(/\r?\n$/, '')
    let lineCount = trimmedContent ? trimmedContent.split(/\r?\n/).length : 0
    // Fallback for VitePress `<<<` code snippets whose content is resolved inside defaultFence.
    if (lineCount === 0) {
      lineCount = (rendered.match(/<span class="line"/g) ?? []).length
    }

    const isIgnoredLang = ignoreLangs.has(lang)
    const shouldFold = forceFold || (!isIgnoredLang && lineCount > threshold)
    if (!shouldFold) {
      return rendered
    }

    const isEn = isEnglishPage(env as Record<string, unknown> | undefined)
    const langLabel = escapeHtml(formatLangLabel(lang))
    const titleHtml = customTitle
      ? `<span class="vp-code-fold-title">${escapeHtml(customTitle)}</span>`
      : ''
    const linesText = isEn
      ? `${lineCount} ${lineCount === 1 ? 'line' : 'lines'}`
      : `${lineCount} 行`
    const expandText = isEn ? 'Expand code' : '展开代码'
    const collapseText = isEn ? 'Collapse' : '收起代码'
    const openAttr = defaultOpen ? ' open' : ''

    return [
      `<details class="vp-code-fold"${openAttr}>`,
      `<summary class="vp-code-fold-summary">`,
      `<span class="vp-code-fold-meta">`,
      `<span class="vp-code-fold-chevron" aria-hidden="true"></span>`,
      `<span class="vp-code-fold-lang">${langLabel}</span>`,
      titleHtml,
      `<span class="vp-code-fold-lines">${linesText}</span>`,
      `</span>`,
      `<span class="vp-code-fold-action">`,
      `<span class="vp-code-fold-expand">${expandText}</span>`,
      `<span class="vp-code-fold-collapse">${collapseText}</span>`,
      `</span>`,
      `</summary>`,
      `<div class="vp-code-fold-body">${rendered}</div>`,
      `</details>`,
    ].join('')
  }
}
