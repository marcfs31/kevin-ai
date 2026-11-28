import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { App } from './App';
import { BACKUP_KEY, STORAGE_KEY } from './lib/storage';
import { DONE, FINISH, FINISH_TOOLS, USAGE, axeViolations, delta, mockFetch, modelsResponse, sseResponse, toolCallDelta } from './test/helpers';

function renderApp(languages: readonly string[] = ['en-US']) {
  return render(<App storage={localStorage} languages={languages} />);
}

/** Tools are on by default; these tests are about a chat without them. */
function toolsOff() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, activeId: null, conversations: [], settings: { tools: false } }));
}

function typeAndSend(text: string) {
  const box = screen.getByLabelText('Message');
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: 'Enter' });
}

function bodyOf(fetchMock: ReturnType<typeof mockFetch>, call: number) {
  const chats = fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/v1/chat/completions'));
  return JSON.parse(String(chats[call]?.[1]?.body));
}

/** A reply that never ends until the request is aborted. */
function heldReply(init: RequestInit | undefined) {
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(delta('partial')));
      init?.signal?.addEventListener('abort', () => controller.error(new DOMException('aborted', 'AbortError')));
    },
  });
  return new Response(stream, { status: 200 });
}

/** The number in the box with this label inside a list of boxes. */
const boxValue = (list: HTMLElement, label: string) => within(list).getByText(label).nextElementSibling?.textContent;

describe('App', () => {
  it('sends with Enter, streams the reply and shows its statistics', async () => {
    const fetchMock = mockFetch(() => sseResponse([delta('Hello'), delta(' **world**'), FINISH, USAGE, DONE]));
    renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    typeAndSend('hi there');
    expect(await screen.findByText('world')).toBeTruthy();
    expect(within(screen.getByRole('log')).getByText('hi there')).toBeTruthy();
    expect(within(screen.getByRole('log')).getByText('You')).toBeTruthy();
    expect(within(screen.getByRole('log')).getByText('Assistant')).toBeTruthy();
    const stats = await screen.findByLabelText('Reply statistics');
    expect(stats.textContent).toContain('12 prompt tokens');
    expect(stats.textContent).toContain('8 from cache');
    expect(bodyOf(fetchMock, 0)).toMatchObject({ messages: [{ role: 'user', content: 'hi there' }], stream: true, stream_options: { include_usage: true } });
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
    expect(saved.conversations[0].messages[1].content).toBe('Hello **world**');
  });

  it('counts tokens read and written: estimated while streaming, real once usage arrives, summed per chat', async () => {
    const usage = (p: number, c: number) => `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: p, completion_tokens: c } })}\n\n`;
    let n = 0;
    mockFetch((_url, init) => {
      n += 1;
      return n === 1 ? heldReply(init) : sseResponse([delta('ok'), FINISH, usage(30, 5), DONE]);
    });
    renderApp();
    typeAndSend('x'.repeat(35));
    await screen.findByText('partial');
    const live = screen.getAllByLabelText('Tokens used by this reply').pop();
    expect(live?.textContent).toBe('Read ≈10 · written ≈1 tokens · ≈ means estimated');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    await screen.findByText('Stopped.');
    // A stopped reply is still counted, as an estimate.
    const totals = await screen.findByLabelText('Totals for this chat');
    expect(boxValue(totals, 'Read')).toBe('≈10');
    expect(boxValue(totals, 'Written')).toBe('≈1');
    expect(screen.getByLabelText('This chat').textContent).toContain('≈ means estimated');

    typeAndSend('again');
    await waitFor(() => expect(boxValue(screen.getByLabelText('Totals for this chat'), 'Read')).toBe('≈40'));
    expect(boxValue(screen.getByLabelText('Totals for this chat'), 'Written')).toBe('≈6');
    // Real usage replaces the estimate for that reply; the chat total stays marked while one estimate remains.
    const replies = screen.getAllByLabelText('Tokens used by this reply');
    expect(replies[replies.length - 1]?.textContent).toBe('Read 30 · written 5 tokens');
  });

  it('shows a chat total without a mark when every reply has real usage, in Spanish', async () => {
    toolsOff();
    mockFetch(() => sseResponse([delta('Hola'), FINISH, USAGE, DONE]));
    renderApp(['es-ES']);
    const box = screen.getByLabelText('Mensaje');
    fireEvent.change(box, { target: { value: 'hola' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    const totals = await screen.findByLabelText('Totales de este chat');
    expect(boxValue(totals, 'Leídos')).toBe('12');
    expect(boxValue(totals, 'Escritos')).toBe('3');
    expect(screen.getByLabelText('Este chat').textContent).not.toContain('≈');
    expect(screen.getByLabelText('Tokens usados por esta respuesta').textContent).toBe('Leídos 12 · escritos 3 tokens');
  });

  it('shows the context as one bar of boxes with their numbers', async () => {
    toolsOff();
    mockFetch(() => sseResponse([delta('Hola'), FINISH, USAGE, DONE]), () => modelsResponse({ context_length: 100 }));
    renderApp();
    await screen.findByText('Context: 100 tokens');
    expect(screen.queryByLabelText('This chat')).toBeNull();
    typeAndSend('hi');
    const bar = await screen.findByRole('img', { name: 'Context: prompt 12 tokens, last reply 3, free 85 of 100 (15% full)' });
    const legend = screen.getByRole('list', { name: 'Context figures' });
    expect(boxValue(legend, 'Prompt')).toBe('12');
    expect(boxValue(legend, 'Last reply')).toBe('3');
    expect(boxValue(legend, 'Free')).toBe('85');
    expect(bar.querySelectorAll('.seg')).toHaveLength(3);          // the strip itself: prompt, reply and free
    expect(screen.getByLabelText('This chat').textContent).toContain('15% of 100 tokens');
  });

  it('keeps the stats in a pane on the right that can be hidden for a wider chat, and brought back, and remembers the choice', async () => {
    toolsOff();
    mockFetch(() => sseResponse([delta('Hola'), FINISH, USAGE, DONE]), () => modelsResponse({ context_length: 100 }));
    renderApp();
    await screen.findByText('Context: 100 tokens');
    const pane = screen.getByRole('complementary', { name: 'Chat stats' });
    expect(pane.textContent).toContain('appear here once the chat has a message');
    expect(screen.queryByRole('button', { name: 'Show chat stats' })).toBeNull();
    typeAndSend('hi');
    await within(pane).findByRole('img', { name: /Context: prompt/ });
    expect(pane.contains(screen.getByLabelText('This chat'))).toBe(true);          // the stats are in the pane, not in the chat column
    fireEvent.click(within(pane).getByRole('button', { name: 'Hide' }));
    expect(screen.queryByRole('complementary', { name: 'Chat stats' })).toBeNull();
    await act(async () => undefined);
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings.statsPane).toBe('closed');
    fireEvent.click(screen.getByRole('button', { name: 'Show chat stats' }));
    expect(screen.getByRole('complementary', { name: 'Chat stats' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Show chat stats' })).toBeNull();
    await act(async () => undefined);
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings.statsPane).toBe('open');
  });

  it('starts with the pane hidden when it was hidden before', async () => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, activeId: null, conversations: [], settings: { tools: false, statsPane: 'closed' } }));
    mockFetch(() => sseResponse([DONE]), () => modelsResponse({ context_length: 100 }));
    renderApp();
    await screen.findByText('Context: 100 tokens');
    expect(screen.queryByRole('complementary', { name: 'Chat stats' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Show chat stats' })).toBeTruthy();
  });

  it('moves the context bar and the totals while the reply is still being written', async () => {
    toolsOff();
    mockFetch((_u, init) => heldReply(init), () => modelsResponse({ context_length: 1000 }));
    renderApp();
    await screen.findByText('Context: 1,000 tokens');
    typeAndSend('x'.repeat(35));
    await screen.findByText('partial');
    // The reply is not finished and has no usage yet: the figures are the live estimates.
    const bar = screen.getByRole('img', { name: 'Context: prompt ≈10 tokens, last reply 1, free ≈989 of 1,000 (1% full)' });
    expect(bar).toBeTruthy();
    expect(boxValue(screen.getByRole('list', { name: 'Context figures' }), 'Last reply')).toBe('1');
    const totals = screen.getByLabelText('Totals for this chat');
    expect(boxValue(totals, 'Read')).toBe('≈10');
    expect(boxValue(totals, 'Written')).toBe('≈1');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    await screen.findByText('Stopped.');
    // Once it ends the same reply is counted from the finished message, not twice.
    expect(boxValue(screen.getByLabelText('Totals for this chat'), 'Written')).toBe('≈1');
    expect(boxValue(screen.getByLabelText('Totals for this chat'), 'Read')).toBe('≈10');
  });

  describe('MCP tools', () => {
    const TOOLS_LIST = {
      ok: true,
      tools: [
        { name: 'read_file', title: 'read_file', description: 'Read the contents of a file', inputSchema: { type: 'object' }, readOnly: true, tokens: 40 },
        { name: 'write_file', title: 'write_file', description: 'Write a file', inputSchema: { type: 'object' }, readOnly: false, tokens: 40 },
      ],
    };
    const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

    /** Saved settings with the tools switch and a server on, then a fake service and a model that calls `tool`. */
    function setup(opts: { tool?: string; args?: string; internet?: boolean; servers?: Record<string, { on: boolean; disabledTools: string[] }>; toolsOn?: boolean; alwaysAllow?: string[] } = {}) {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1, activeId: null, conversations: [],
          settings: {
            tools: opts.toolsOn ?? true, internet: { on: opts.internet ?? false, searchUrl: '' },
            toolsConfig: { servers: opts.servers ?? { fs: { on: true, disabledTools: [] } }, budgetTokens: 1500, approval: 'readonly-free', alwaysAllow: opts.alwaysAllow ?? [] },
          },
        }),
      );
      let step = 0;
      const fetchMock = mockFetch((url) => {
        if (url === '/tools/status') return json({ ok: true, servers: [{ id: 'fs', title: 'fs', kind: 'stdio', network: false, state: 'stopped' }, { id: 'net', title: 'net', kind: 'stdio', network: true, state: 'stopped' }, { id: 'project', title: 'Projects', kind: 'stdio', network: false, state: 'stopped' }], catalog: [] });
        if (url.startsWith('/tools/servers/') && url.includes('/tools?')) return json(TOOLS_LIST);
        if (url.endsWith('/call')) return json({ ok: true, content: 'wrote it', isError: false });
        step += 1;
        return step === 1 && opts.tool ? sseResponse([toolCallDelta('c1', opts.tool, opts.args ?? '{"path":"/x"}'), FINISH_TOOLS, DONE]) : sseResponse([delta('all done'), FINISH, DONE]);
      });
      return fetchMock;
    }
    const urls = (f: ReturnType<typeof mockFetch>) => f.mock.calls.map(([u]) => String(u));
    const calls = (f: ReturnType<typeof mockFetch>) => f.mock.calls.filter(([u]) => String(u).endsWith('/call'));
    const ready = (f: ReturnType<typeof mockFetch>) => waitFor(() => expect(urls(f).some((u) => u.includes('/tools/servers/fs/tools'))).toBe(true));

    it('offers the tools of the servers that are on, picked for the message, and asks before a write', async () => {
      const f = setup({ tool: 'fs__write_file' });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      const card = await screen.findByRole('alertdialog');
      expect(card.textContent).toContain('Allow fs · write_file?');
      expect(card.textContent).toContain('"path": "/x"');
      const names = (bodyOf(f, 0).tools as { function: { name: string } }[]).map((t) => t.function.name);
      expect(names).toEqual(expect.arrayContaining(['calculator', 'current_time', 'find_tools', 'fs__write_file']));
      expect(calls(f)).toHaveLength(0);                       // nothing ran yet
      fireEvent.click(within(card).getByRole('button', { name: 'Allow once' }));
      expect(await screen.findByText('all done')).toBeTruthy();
      expect(calls(f)).toHaveLength(1);
      expect(JSON.parse(String(calls(f)[0]?.[1]?.body))).toEqual({ name: 'write_file', arguments: { path: '/x' }, internet: false });
      expect(screen.queryByRole('alertdialog')).toBeNull();
    });

    it('shows the tool calls open while tools are in use, and folds them again when the run ends', async () => {
      const f = setup({ tool: 'fs__write_file' });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      const card = await screen.findByRole('alertdialog');
      const trace = document.querySelector('details.trace') as HTMLDetailsElement;
      expect(trace.open).toBe(true);                                    // waiting for the answer: what is being allowed is in view
      expect(trace.textContent).toContain('"path":"/x"');
      fireEvent.click(within(card).getByRole('button', { name: 'Allow once' }));
      expect(await screen.findByText('all done')).toBeTruthy();
      await waitFor(() => expect((document.querySelector('details.trace') as HTMLDetailsElement).open).toBe(false));   // the run is over: folded, to keep the chat short
    });

    it('does not run a call that is denied, and tells the model so', async () => {
      const f = setup({ tool: 'fs__write_file' });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Deny' }));
      expect(await screen.findByText('all done')).toBeTruthy();
      expect(calls(f)).toHaveLength(0);
      const second = bodyOf(f, 1).messages as { role: string; content: string }[];
      expect(second.find((m) => m.role === 'tool')?.content).toBe('error: the user did not allow this tool call');
    });

    it('remembers "always allow this tool" and does not ask again', async () => {
      const f = setup({ tool: 'fs__write_file' });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      fireEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Always allow this tool' }));
      await screen.findByText('all done');
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings.toolsConfig.alwaysAllow).toEqual(['fs/write_file']);
      expect(calls(f)).toHaveLength(1);
    });

    it('runs a read-only tool without asking', async () => {
      const f = setup({ tool: 'fs__read_file' });
      renderApp();
      await ready(f);
      typeAndSend('read my file');
      expect(await screen.findByText('all done')).toBeTruthy();
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(calls(f)).toHaveLength(1);
    });

    it('works in a project on this Mac when that host is on: its list, its tools and its calls come from /tools-local', async () => {
      const inner = setup({ tool: 'project__read_file', args: '{"project":"other","path":"a.txt"}', servers: { project: { on: true, disabledTools: [] } } });
      const stored = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
      stored.settings.toolsConfig.localHost = true;
      localStorage.setItem(STORAGE_KEY, JSON.stringify(stored));
      const wrapped = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === '/tools/projects') return json({ ok: true, projects: [], freeGb: 400 });
        if (url === '/tools-local/projects') return json({ ok: true, projects: [{ id: 'notes', title: 'Notes', defaultBranch: 'main', allowMain: false, hasRemote: false, commands: ['test'] }], freeGb: 50 });
        if (url === '/tools-local/status') return json({ ok: true, servers: [{ id: 'project', title: 'Projects', kind: 'stdio', network: false, state: 'stopped' }], catalog: [] });
        if (url.startsWith('/tools-local/servers/project/tools')) return json(TOOLS_LIST);
        if (url === '/tools-local/servers/project/call') return json({ ok: true, content: String(init?.body).includes('"git_status"') ? '## main\nno changes' : 'file text', isError: false });
        return inner(input, init);
      });
      vi.stubGlobal('fetch', wrapped);
      renderApp();
      fireEvent.change(await screen.findByLabelText('Project'), { target: { value: 'local:notes' } });
      expect(await screen.findByText('main · 0 changed')).toBeTruthy();
      typeAndSend('read a.txt');
      expect(await screen.findByText('all done')).toBeTruthy();
      const system = String((bodyOf(inner, 0).messages as { content: string }[])[0]?.content);
      expect(system).toContain('You are working in the project "Notes"');
      const sent = wrapped.mock.calls.filter(([u, i]) => String(u) === '/tools-local/servers/project/call' && String(i?.body).includes('"read_file"'));
      expect(sent).toHaveLength(1);
      expect(JSON.parse(String(sent[0]?.[1]?.body)).arguments).toEqual({ project: 'notes', path: 'a.txt' });
      expect(wrapped.mock.calls.some(([u, i]) => String(u) === '/tools/servers/project/call' && String(i?.body).includes('"read_file"'))).toBe(false);
      await act(async () => undefined);
      const conv = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0];
      expect([conv.projectId, conv.projectHost]).toEqual(['notes', 'local']);
    });

    it('never asks the Mac\'s tool service while the host is off', async () => {
      const inner = setup({ servers: { project: { on: true, disabledTools: [] } } });
      const wrapped = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => (String(input) === '/tools/projects' ? json({ ok: true, projects: [], freeGb: 1 }) : inner(input, init)));
      vi.stubGlobal('fetch', wrapped);
      renderApp();
      await waitFor(() => expect(urls(inner).some((u) => u.includes('/tools/servers/project/tools'))).toBe(true));
      expect(wrapped.mock.calls.some(([u]) => String(u).startsWith('/tools-local'))).toBe(false);
    });

    it('follows a workflow of the project: the model ticks a step, the checklist and the saved chat follow', async () => {
      const inner = setup({ tool: 'workflow_step', args: '{"step":1,"status":"done","note":"tests pass"}', servers: { project: { on: true, disabledTools: [] } } });
      const flows = { workflows: [{ id: 'ship', title: 'Ship it', steps: ['Run the tests', 'Commit'] }] };
      const wrapped = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === '/tools/projects') return json({ ok: true, projects: [{ id: 'demo', title: 'Demo', defaultBranch: 'main', allowMain: false, hasRemote: false, commands: [] }], freeGb: 400 });
        if (url.endsWith('/call') && String(init?.body).includes('"fs_read"')) return json({ ok: true, content: `.kevin/workflows.json lines 1-1 of 1\n${JSON.stringify(flows)}`, isError: false });
        if (url.endsWith('/call') && String(init?.body).includes('"git_status"')) return json({ ok: true, content: '## main\nno changes', isError: false });
        return inner(input, init);
      });
      vi.stubGlobal('fetch', wrapped);
      renderApp();
      await waitFor(() => expect(urls(inner).some((u) => u.includes('/tools/servers/project/tools'))).toBe(true));
      fireEvent.change(await screen.findByLabelText('Project'), { target: { value: 'server:demo' } });
      fireEvent.click(await screen.findByRole('button', { name: 'Start' }));
      expect(await screen.findByText('0 of 2 steps resolved')).toBeTruthy();
      typeAndSend('ship it');
      expect(await screen.findByText('all done')).toBeTruthy();
      expect(await screen.findByText('1 of 2 steps resolved')).toBeTruthy();
      expect(screen.queryByRole('alertdialog')).toBeNull();                 // ticking a step never asks
      const system = String((bodyOf(inner, 0).messages as { content: string }[])[0]?.content);
      expect(system).toContain('You are following the workflow "Ship it"');
      expect(system).toContain('1. Run the tests');
      expect(system).not.toContain('[todo]');
      const second = bodyOf(inner, 1).messages as { role: string; content: string }[];
      expect(second.find((m) => m.role === 'tool')?.content).toBe('step 1 is now done. Next: 2. [todo] Commit');
      await act(async () => undefined);
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].workflow;
      expect(saved.steps.map((s: { status: string }) => s.status)).toEqual(['done', 'todo']);
      expect(saved.steps[0].note).toBe('tests pass');
      // The next message: the system message is unchanged and the new status rides with the user's message.
      typeAndSend('and now?');
      await waitFor(() => expect(bodyOf(inner, 2)).toBeTruthy());
      const third = bodyOf(inner, 2).messages as { role: string; content: string }[];
      expect(third[0]?.content).toBe(system);
      expect(third.filter((m) => m.role === 'user').map((m) => m.content)).toEqual(['ship it', 'and now?\n\nWorkflow "Ship it" now stands: 1. [done] Run the tests (tests pass) 2. [todo] Commit']);
      expect(bodyOf(inner, 2).tools).toEqual(bodyOf(inner, 1).tools);
    });

    it('works in the chosen project: shows its git state, tells the model, and always sends its id', async () => {
      const inner = setup({ tool: 'project__read_file', args: '{"project":"other","path":"a.txt"}', servers: { project: { on: true, disabledTools: [] } } });
      const wrapped = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url === '/tools/projects') return json({ ok: true, projects: [{ id: 'demo', title: 'Demo', defaultBranch: 'main', allowMain: false, hasRemote: false, commands: ['test'] }], freeGb: 400 });
        if (url.endsWith('/call') && String(init?.body).includes('"git_status"')) return json({ ok: true, content: '## kevin/work\n M a.txt', isError: false });
        return inner(input, init);
      });
      vi.stubGlobal('fetch', wrapped);
      renderApp();
      await waitFor(() => expect(urls(inner).some((u) => u.includes('/tools/servers/project/tools'))).toBe(true));
      fireEvent.change(await screen.findByLabelText('Project'), { target: { value: 'server:demo' } });
      expect(await screen.findByText('kevin/work · 1 changed')).toBeTruthy();
      typeAndSend('read a.txt');
      expect(await screen.findByText('all done')).toBeTruthy();
      const system = String((bodyOf(inner, 0).messages as { content: string }[])[0]?.content);
      expect(system).toContain('You are working in the project "Demo"');
      expect(system).toContain('run_demo_test');
      const call = wrapped.mock.calls.map(([, init]) => String(init?.body)).find((b) => b.includes('"read_file"'));
      expect(JSON.parse(call ?? '{}').arguments).toEqual({ project: 'demo', path: 'a.txt' });
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].projectId).toBe('demo');
    });

    it('refuses the call when Stop is pressed while the question is open', async () => {
      const f = setup({ tool: 'fs__write_file' });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      await screen.findByRole('alertdialog');
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
      await screen.findByText('Stopped.');
      expect(screen.queryByRole('alertdialog')).toBeNull();
      expect(calls(f)).toHaveLength(0);
    });

    it('keeps a server that needs the internet out while it is off, and asks it with the flag once it is on', async () => {
      const servers = { fs: { on: true, disabledTools: [] }, net: { on: true, disabledTools: [] } };
      const off = setup({ servers });
      renderApp();
      await ready(off);
      expect(urls(off).some((u) => u.includes('/tools/servers/net/'))).toBe(false);
      cleanup();
      vi.unstubAllGlobals();
      const on = setup({ servers, internet: true });
      renderApp();
      await waitFor(() => expect(urls(on)).toContain('/tools/servers/net/tools?internet=1'));
      expect(urls(on)).toContain('/tools/servers/fs/tools?internet=1');
    });

    it('asks the service about nothing and sends no tools while the tools switch is off', async () => {
      const f = setup({ toolsOn: false });
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      typeAndSend('please write a file');
      await screen.findByText('all done');
      expect(urls(f).some((u) => u.startsWith('/tools/'))).toBe(false);
      expect('tools' in bodyOf(f, 0)).toBe(false);
    });

    it('does not ask about a tool the user turned off', async () => {
      const f = setup({ tool: 'fs__write_file', servers: { fs: { on: true, disabledTools: ['write_file'] } } });
      renderApp();
      await ready(f);
      typeAndSend('please write a file');
      await screen.findByText('all done');
      const names = (bodyOf(f, 0).tools as { function: { name: string } }[]).map((t) => t.function.name);
      expect(names).not.toContain('fs__write_file');
      expect(screen.queryByRole('alertdialog')).toBeNull();
    });
  });

  describe('Settings: tools and internet', () => {
    const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
    const STATUS = {
      ok: true,
      configError: null,
      servers: [{ id: 'fs', title: 'Files', kind: 'stdio', network: false, catalog: 'filesystem', state: 'stopped', error: null, tools: null }, { id: 'net', title: 'Web fetch', kind: 'stdio', network: true, catalog: null, state: 'failed', error: 'cannot run uvx', tools: null }],
      catalog: [
        { id: 'filesystem', title: 'Files', description: 'Read and write files', runtime: 'node', network: false, verified: false, added: true },
        { id: 'time', title: 'Time', description: 'Time zones', runtime: 'python', network: false, verified: false, added: false },
        { id: 'fetch', title: 'Fetch', description: 'Read a URL', runtime: 'python', network: true, verified: false, added: false },
      ],
    };
    const LIST = { ok: true, tools: [
      { name: 'read_file', title: 'read_file', description: 'Read a file', inputSchema: { type: 'object' }, readOnly: true, tokens: 120 },
      { name: 'write_file', title: 'write_file', description: 'Write a file', inputSchema: { type: 'object' }, readOnly: false, tokens: 130 },
    ] };

    function open(opts: { service?: boolean; saved?: Record<string, unknown>; extra?: (url: string, init?: RequestInit) => Response | null } = {}) {
      if (opts.saved) localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, activeId: null, conversations: [], settings: opts.saved }));
      const fetchMock = mockFetch((url, init) => {
        const x = opts.extra?.(url, init);
        if (x) return x;
        if (opts.service === false && url.startsWith('/tools/')) return json({ ok: false, error: { code: 'upstream_unreachable', message: 'the tool service is not reachable' } }, 502);
        if (url === '/tools/status') return json(STATUS);
        if (url.includes('/tools/servers/fs/tools')) return json(LIST);
        return json({ ok: true });
      });
      renderApp();
      return fetchMock;
    }
    const settings = async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
      return await screen.findByRole('region', { name: 'Tools and internet' });
    };
    const saved = () => JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings;

    it('says when the tool service is not reachable, quietly, and recovers on Retry', async () => {
      let up = false;
      open({ extra: (url) => (url === '/tools/status' && up ? json(STATUS) : url.startsWith('/tools/') ? json({ ok: false, error: { code: 'upstream_unreachable', message: 'the tool service is not reachable' } }, 502) : null) });
      const panel = await settings();
      expect(await within(panel).findByText(/The tool service is not reachable/)).toBeTruthy();
      expect(screen.queryByRole('alert')).toBeNull();
      up = true;
      fireEvent.click(within(panel).getByRole('button', { name: 'Retry' }));
      expect(await within(panel).findByText('Reachable.')).toBeTruthy();
    });

    it('lists the servers with their state, and turns one on, which is saved and needs the tools switch', async () => {
      open({ saved: { tools: false } });
      const panel = await settings();
      const files = (await within(panel).findByLabelText('Use Files')) as HTMLInputElement;
      expect(files.disabled).toBe(true);                       // "Let the model use tools" is off
      expect(within(panel).getByText('Turn on "Let the model use tools" above for the servers below to be used.')).toBeTruthy();
      fireEvent.click(screen.getByLabelText('Let the model use tools'));
      expect(files.disabled).toBe(false);
      fireEvent.click(files);
      expect(saved().toolsConfig.servers.fs).toEqual({ on: true, disabledTools: [] });
      expect(within(panel).getByText(/failed to start · needs the internet/)).toBeTruthy();
      expect(within(panel).getByText('cannot run uvx')).toBeTruthy();
    });

    it('shows a server\'s tools with read-only or asks first and their cost, and a tool can be switched off', async () => {
      open({ saved: { tools: true, toolsConfig: { servers: { fs: { on: true, disabledTools: [] } } } } });
      const panel = await settings();
      fireEvent.click(await within(panel).findByText('2 tools'));
      expect(within(panel).getByText(/read-only · ≈\d+ tokens/)).toBeTruthy();
      expect(within(panel).getByText(/asks first · ≈\d+ tokens/)).toBeTruthy();
      fireEvent.click(within(panel).getByLabelText('Offer write_file'));
      expect(saved().toolsConfig.servers.fs.disabledTools).toEqual(['write_file']);
      fireEvent.click(within(panel).getByLabelText('Offer write_file'));
      expect(saved().toolsConfig.servers.fs.disabledTools).toEqual([]);
    });

    it('keeps the internet off by default, shows a badge when it is on, and tests the search address', async () => {
      const f = open({ extra: (url) => (url === '/tools/search' ? json({ ok: true, content: '1. One\n   u\n   c\n2. Two\n   u\n   c', isError: false }) : null) });
      const panel = await settings();
      const box = within(panel).getByLabelText('Allow the tools to use the internet') as HTMLInputElement;
      const url = within(panel).getByLabelText('Web search address (a SearXNG instance)') as HTMLInputElement;
      expect(box.checked).toBe(false);
      expect(url.disabled).toBe(true);
      expect(url.value).toBe('http://127.0.0.1:8888');
      expect(screen.queryByText('Internet on')).toBeNull();
      fireEvent.click(box);
      expect(screen.getByText('Internet on')).toBeTruthy();
      expect(saved().internet).toEqual({ on: true, searchUrl: 'http://127.0.0.1:8888' });
      fireEvent.change(url, { target: { value: ' http://127.0.0.1:8888 ' } });
      expect(saved().internet).toEqual({ on: true, searchUrl: 'http://127.0.0.1:8888' });
      fireEvent.click(within(panel).getByRole('button', { name: 'Test search' }));
      expect(await within(panel).findByText('Search works: 2 results.')).toBeTruthy();
      const post = f.mock.calls.find(([u]) => String(u) === '/tools/search');
      expect(JSON.parse(String(post?.[1]?.body))).toEqual({ query: 'test', searchUrl: 'http://127.0.0.1:8888', internet: true });
    });

    it('reports a failing search test and cannot test without the switch and an address', async () => {
      open({ extra: (url) => (url === '/tools/search' ? json({ ok: false, error: { code: 'search_failed', message: 'the search server answered 500' } }, 502) : null), saved: { internet: { on: true, searchUrl: 'http://127.0.0.1:8888' } } });
      const panel = await settings();
      fireEvent.click(await within(panel).findByRole('button', { name: 'Test search' }));
      expect((await within(panel).findByText(/Search failed/)).textContent).toContain('500');
      fireEvent.click(within(panel).getByLabelText('Allow the tools to use the internet'));
      expect((within(panel).getByRole('button', { name: 'Test search' }) as HTMLButtonElement).disabled).toBe(true);
    });

    it('offers only what is not added from the catalog, adds it through the service, and a network entry waits for the internet', async () => {
      let added = '';
      const f = open({ extra: (url, init) => (url.startsWith('/tools/catalog/') ? ((added = `${url} ${String(init?.body)}`), json({ ok: true, added: true })) : null) });
      const panel = await settings();
      expect(within(panel).queryByRole('button', { name: 'Add Files' })).toBeNull();
      const fetchBtn = (await within(panel).findByRole('button', { name: 'Add Fetch' })) as HTMLButtonElement;
      expect(fetchBtn.disabled).toBe(true);
      expect(within(panel).getByText('Turn the internet on to add it.')).toBeTruthy();
      fireEvent.click(within(panel).getByRole('button', { name: 'Add Time' }));
      await waitFor(() => expect(added).toBe('/tools/catalog/time/add {"internet":false}'));
      fireEvent.click(within(panel).getByLabelText('Allow the tools to use the internet'));
      expect((within(panel).getByRole('button', { name: 'Add Fetch' }) as HTMLButtonElement).disabled).toBe(false);
      expect(f.mock.calls.filter(([u]) => String(u) === '/tools/status').length).toBeGreaterThan(1);       // the list was refreshed
    });

    it('shows a failed add', async () => {
      open({ extra: (url) => (url === '/tools/catalog/time/add' ? json({ ok: false, error: { code: 'bad_config', message: 'mcp.json: broken' } }, 500) : null) });
      const panel = await settings();
      fireEvent.click(await within(panel).findByRole('button', { name: 'Add Time' }));
      expect((await within(panel).findByRole('alert')).textContent).toContain('500');
    });

    it('sets the budget with a cost, the approval mode, and forgets an always-allowed tool', async () => {
      open({ saved: { tools: true, toolsConfig: { servers: { fs: { on: true, disabledTools: [] } }, alwaysAllow: ['fs/write_file'] } } });
      const panel = await settings();
      await within(panel).findByText('Tool definitions per step: up to 1,500 tokens');
      expect(within(panel).getByText(/add up to ≈\d+ tokens/)).toBeTruthy();
      fireEvent.change(within(panel).getByLabelText(/Tool definitions per step/), { target: { value: '3000' } });
      expect(saved().toolsConfig.budgetTokens).toBe(3000);
      fireEvent.change(within(panel).getByLabelText('Ask before running a tool'), { target: { value: 'always' } });
      expect(saved().toolsConfig.approval).toBe('always');
      fireEvent.click(within(panel).getByRole('button', { name: 'Ask again about fs/write_file' }));
      expect(saved().toolsConfig.alwaysAllow).toEqual([]);
      expect(within(panel).queryByText('Tools you stopped being asked about')).toBeNull();
    });

    it('is in Spanish', async () => {
      mockFetch((url) => (url === '/tools/status' ? json(STATUS) : json({ ok: true })));
      renderApp(['es-ES']);
      fireEvent.click(await screen.findByRole('button', { name: 'Ajustes' }));
      const panel = await screen.findByRole('region', { name: 'Herramientas e internet' });
      expect(await within(panel).findByLabelText('Usar Files')).toBeTruthy();
      expect(within(panel).getByLabelText('Permitir que las herramientas usen internet')).toBeTruthy();
      expect(within(panel).getByRole('button', { name: 'Añadir Time' })).toBeTruthy();
    });

    it('has no axe violations with the panel open, servers listed and a tool list expanded', async () => {
      mockFetch((url) => (url === '/tools/status' ? json(STATUS) : url.includes('/tools/servers/fs/tools') ? json(LIST) : json({ ok: true })));
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, activeId: null, conversations: [], settings: { tools: true, internet: { on: true, searchUrl: 'http://127.0.0.1:8888' }, toolsConfig: { servers: { fs: { on: true, disabledTools: [] } }, alwaysAllow: ['fs/write_file'] } } }));
      const { container } = renderApp();
      const panel = await settings();
      fireEvent.click(await within(panel).findByText('2 tools'));
      expect(await axeViolations(container)).toEqual([]);
    });
  });

  describe('effort and speed', () => {
    const pick = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
    const chatCalls = (fetchMock: ReturnType<typeof mockFetch>) => fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'));

    it('sit next to the model picker with High and Thorough, and choosing a speed sets the effort it starts from', async () => {
      mockFetch(() => sseResponse([FINISH]));
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).value).toBe('high');
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).value).toBe('thorough');
      pick('Speed', 'fast');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).value).toBe('low');
      pick('Speed', 'thorough');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).value).toBe('high');
      // The effort can then be moved on its own, and the speed stays.
      pick('Effort', 'medium');
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).value).toBe('thorough');
    });

    it('shape the request: low caps the answer and does not think, high thinks and may run long, medium keeps your length', async () => {
      const fetchMock = mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      pick('Effort', 'low');
      typeAndSend('one');
      await screen.findByText('ok');
      expect(bodyOf(fetchMock, 0)).toMatchObject({ max_tokens: 512, chat_template_kwargs: { enable_thinking: false } });
      pick('Effort', 'high');
      typeAndSend('two');
      await waitFor(() => expect(chatCalls(fetchMock)).toHaveLength(2));
      expect(bodyOf(fetchMock, 1)).toMatchObject({ max_tokens: 4096, chat_template_kwargs: { enable_thinking: true } });
      pick('Effort', 'medium');
      typeAndSend('three');
      await waitFor(() => expect(chatCalls(fetchMock)).toHaveLength(3));
      expect(bodyOf(fetchMock, 2).chat_template_kwargs).toEqual({ enable_thinking: false });
      expect('max_tokens' in bodyOf(fetchMock, 2)).toBe(false);
    });

    it('belong to the chat: saved with it, the pick carries to the next new chat, and each chat keeps its own', async () => {
      mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      pick('Speed', 'fast');
      typeAndSend('first');
      await screen.findByText('ok');
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0]).toMatchObject({ effort: 'low', speed: 'fast' });
      fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
      // Before its first message a new chat starts from the last pick, like the model.
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).value).toBe('fast');
      pick('Speed', 'balanced');
      typeAndSend('second');
      await waitFor(() => expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations).toHaveLength(2));
      fireEvent.click(screen.getByRole('button', { name: /^first/ }));
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).value).toBe('fast');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).value).toBe('low');
      // NEGATIVE: the second chat was saved as balanced and did not change the first
      fireEvent.click(screen.getByRole('button', { name: /^second/ }));
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).value).toBe('balanced');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).value).toBe('medium');
    });

    it('move the compaction mark with the speed, and are locked while a reply is written', async () => {
      mockFetch((_u, init) => heldReply(init), () => modelsResponse({ context_length: 1000 }));
      renderApp();
      await screen.findByText('Context: 1,000 tokens');
      pick('Speed', 'fast');
      typeAndSend('hello');
      await screen.findByText('partial');
      expect(screen.getByLabelText('This chat').textContent).toContain('The mark at 50%');
      expect((screen.getByLabelText('Effort') as HTMLSelectElement).disabled).toBe(true);
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).disabled).toBe(true);
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
      await screen.findByText('Stopped.');
      expect((screen.getByLabelText('Speed') as HTMLSelectElement).disabled).toBe(false);
    });
  });

  describe('redirecting a reply in progress', () => {
    it('stops it, keeps what was written, and sends the new message next', async () => {
      let n = 0;
      const fetchMock = mockFetch((_u, init) => (++n === 1 ? heldReply(init) : sseResponse([delta('new direction'), FINISH, DONE])));
      renderApp();
      typeAndSend('first');
      await screen.findByText('partial');
      const redirect = screen.getByRole('button', { name: 'Redirect' }) as HTMLButtonElement;
      // NEGATIVE: nothing to send yet, so nothing to redirect with
      expect(redirect.disabled).toBe(true);
      fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'actually, do this instead' } });
      expect(redirect.disabled).toBe(false);
      fireEvent.click(redirect);
      expect(await screen.findByText('new direction')).toBeTruthy();
      // The cut-off reply stays on screen, marked stopped, and the model is sent it with the new message.
      expect(screen.getByText('partial')).toBeTruthy();
      expect(screen.getByText('Stopped.')).toBeTruthy();
      expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(2);
      expect(bodyOf(fetchMock, 1).messages.map((m: { role: string; content: string }) => [m.role, m.content])).toEqual([
        ['user', 'first'],
        ['assistant', 'partial'],
        ['user', 'actually, do this instead'],
      ]);
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages;
      expect(saved.map((m: { role: string; status?: string }) => `${m.role}${m.status ? `:${m.status}` : ''}`)).toEqual(['user', 'assistant:stopped', 'user', 'assistant:done']);
    });

    it('works with Enter, and the box is empty and the reply running again afterwards', async () => {
      let n = 0;
      mockFetch((_u, init) => (++n === 1 ? heldReply(init) : n === 2 ? heldReply(init) : sseResponse([delta('third'), FINISH, DONE])));
      renderApp();
      typeAndSend('one');
      await screen.findByText('partial');
      typeAndSend('two');
      await waitFor(() => expect(n).toBe(2));
      expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('');
      // Redirect again while the second reply streams: the new one keeps both earlier messages.
      await screen.findAllByText('partial');
      typeAndSend('three');
      expect(await screen.findByText('third')).toBeTruthy();
    });

    it('is not offered in a chat that is not the one being written', async () => {
      let n = 0;
      mockFetch((_u, init) => (++n === 1 ? sseResponse([delta('first answer'), FINISH, USAGE, DONE]) : heldReply(init)));
      renderApp();
      typeAndSend('one');
      await screen.findByText('first answer');
      fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
      typeAndSend('two');
      await screen.findByText('partial');
      expect(screen.getByRole('button', { name: 'Redirect' })).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: /^one/ }));
      await screen.findByText('first answer');
      expect(screen.queryByRole('button', { name: 'Redirect' })).toBeNull();
      expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
      await waitFor(() => expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull());
    });
  });

  it('keeps the chat list usable while a reply is being written', async () => {
    let n = 0;
    mockFetch((_u, init) => (++n === 1 ? sseResponse([delta('first answer'), FINISH, USAGE, DONE]) : heldReply(init)));
    renderApp();
    typeAndSend('one');
    await screen.findByText('first answer');
    fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
    typeAndSend('two');
    await screen.findByText('partial');
    // The reply to "two" is running: starting and switching chats are open, deleting waits.
    expect((screen.getByRole('button', { name: 'New chat' }) as HTMLButtonElement).disabled).toBe(false);
    const first = screen.getByRole('button', { name: /^one/ }) as HTMLButtonElement;
    expect(first.disabled).toBe(false);
    expect((screen.getByRole('button', { name: 'Delete “one”' }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole('button', { name: 'Delete all' }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(first);
    expect(await screen.findByText('first answer')).toBeTruthy();
    expect(screen.getByText('A reply is being written in another chat. You can read this one; sending waits until it ends.')).toBeTruthy();
    expect(screen.queryByText('partial')).toBeNull();
    // The running chat says so in the list, and its reply is still there when you come back.
    const second = screen.getByRole('button', { name: /^two/ });
    expect(second.textContent).toContain('writing…');
    fireEvent.click(second);
    expect(await screen.findByText('partial')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    await screen.findByText('Stopped.');
  });

  describe('retry', () => {
    it('offers Retry on a failed reply and asks again from the same point once the server is back', async () => {
      let n = 0;
      const fetchMock = mockFetch(() => {
        if (++n === 1) throw new TypeError('Failed to fetch');
        return sseResponse([delta('back again'), FINISH, USAGE, DONE]);
      });
      renderApp();
      typeAndSend('hello');
      expect(await screen.findByText('Could not reach the server.')).toBeTruthy();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await screen.findByText('back again')).toBeTruthy();
      expect(screen.queryByText('Could not reach the server.')).toBeNull();
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
      expect(bodyOf(fetchMock, 1).messages).toEqual(bodyOf(fetchMock, 0).messages);
      // The failed attempt was replaced, not kept next to the answer.
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages).toHaveLength(2);
    });

    it('fails again with Retry still there when the server is still down', async () => {
      mockFetch(() => {
        throw new TypeError('Failed to fetch');
      });
      renderApp();
      typeAndSend('hello');
      fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
      await waitFor(() => expect(screen.getAllByText('Could not reach the server.')).toHaveLength(1));
      expect(await screen.findByRole('button', { name: 'Retry' })).toBeTruthy();
    });

    it('is not offered for a reply the user stopped, nor while a reply is running, nor on an older failure', async () => {
      let n = 0;
      mockFetch((_u, init) => {
        n += 1;
        if (n === 1) throw new TypeError('Failed to fetch');
        return n === 2 ? sseResponse([delta('ok'), FINISH, DONE]) : heldReply(init);
      });
      renderApp();
      typeAndSend('one');
      await screen.findByRole('button', { name: 'Retry' });
      typeAndSend('two');
      await screen.findByText('ok');
      // "one" failed earlier, but only the last message of the chat gets the button.
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
      typeAndSend('three');
      await screen.findByText('partial');
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
      await screen.findByText('Stopped.');
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    });
  });

  describe('model picker', () => {
    const twoModels = () =>
      new Response(
        JSON.stringify({
          data: [
            { id: 'qwen3.5-4b', context_length: 8192 },
            { id: 'whiterabbitneo-2.5-qwen2.5-coder-7b', context_length: 32768 },
          ],
        }),
        { status: 200 },
      );

    it('lists every model with its context length and sends the chosen one, per conversation', async () => {
      const fetchMock = mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]), twoModels);
      renderApp();
      const select = (await screen.findByLabelText('Model for this chat')) as HTMLSelectElement;
      expect([...select.options].map((o) => o.textContent)).toEqual([
        'qwen3.5-4b · 8,192 tokens of context',
        'whiterabbitneo-2.5-qwen2.5-coder-7b · 32,768 tokens of context',
      ]);
      expect(select.value).toBe('qwen3.5-4b');
      expect(screen.getByText('Context: 8,192 tokens')).toBeTruthy();

      fireEvent.change(select, { target: { value: 'whiterabbitneo-2.5-qwen2.5-coder-7b' } });
      expect(screen.getByText('Context: 32,768 tokens')).toBeTruthy();
      typeAndSend('one');
      await screen.findByText('ok');
      await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
      expect(bodyOf(fetchMock, 0).model).toBe('whiterabbitneo-2.5-qwen2.5-coder-7b');
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].model).toBe('whiterabbitneo-2.5-qwen2.5-coder-7b');

      // The choice belongs to this conversation: a new chat starts on the pick for new chats.
      fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
      fireEvent.change(await screen.findByLabelText('Model for this chat'), { target: { value: 'qwen3.5-4b' } });
      typeAndSend('two');
      await waitFor(() => expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(2));
      expect(bodyOf(fetchMock, 1).model).toBe('qwen3.5-4b');
      fireEvent.click(screen.getByRole('button', { name: /^one/ }));
      await waitFor(() => expect((screen.getByLabelText('Model for this chat') as HTMLSelectElement).value).toBe('whiterabbitneo-2.5-qwen2.5-coder-7b'));
    });

    it('shows no picker and sends no model for a server that lists one model', async () => {
      const fetchMock = mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      expect(screen.queryByLabelText('Model for this chat')).toBeNull();
      typeAndSend('hi');
      await screen.findByText('ok');
      expect(bodyOf(fetchMock, 0)).not.toHaveProperty('model');
    });

    it('is in Spanish and is disabled while a reply streams', async () => {
      mockFetch((_url, init) => heldReply(init), twoModels);
      renderApp(['es-ES']);
      const select = (await screen.findByLabelText('Modelo de este chat')) as HTMLSelectElement;
      expect(select.options[1]?.textContent).toBe('whiterabbitneo-2.5-qwen2.5-coder-7b · 32.768 tokens de contexto');
      const box = screen.getByLabelText('Mensaje');
      fireEvent.change(box, { target: { value: 'hola' } });
      fireEvent.keyDown(box, { key: 'Enter' });
      await screen.findByText('partial');
      expect(select.disabled).toBe(true);
    });

    it('hides an API model while the internet is off and lists it when the internet is on', async () => {
      mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'api:gpt-4.1-mini', context_length: 128000, kevin: { source: 'api' } },
              ],
            }),
            { status: 200 },
          ),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      expect(screen.queryByRole('option', { name: /gpt-4\.1-mini/ })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
      fireEvent.click(await screen.findByLabelText('Allow the tools to use the internet'));
      const select = (await screen.findByLabelText('Model for this chat')) as HTMLSelectElement;
      const apiOption = [...select.options].find((o) => o.value === 'api:gpt-4.1-mini');
      expect(apiOption?.textContent).toContain('gpt-4.1-mini');
      expect(apiOption?.textContent).not.toContain('api:');
    });

    it('refuses to send a saved API model while the internet is off and keeps that id', async () => {
      const fetchMock = mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'api:gpt-4.1-mini', context_length: 128000, kevin: { source: 'api' } },
              ],
            }),
            { status: 200 },
          ),
      );
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: {},
          conversations: [{ id: 'c', title: 'API chat', createdAt: 1, updatedAt: 1, model: 'api:gpt-4.1-mini', effort: 'medium', speed: 'balanced', messages: [] }],
        }),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      expect(screen.getByText('Turn on internet in Settings to use an API model.')).toBeTruthy();
      fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'hi from api' } });
      expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(true);
      fireEvent.keyDown(screen.getByLabelText('Message'), { key: 'Enter' });
      expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(0);
      expect(within(screen.getByRole('log')).queryByText('hi from api')).toBeNull();
      expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('hi from api');
      await act(async () => undefined);
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].model).toBe('api:gpt-4.1-mini');
    });

    it('keeps a saved API model on the request when the catalog no longer lists it', async () => {
      const messages = Array.from({ length: 4 }, (_, i) => [
        { id: `u${i}`, role: 'user', content: `question ${i}`, typed: `question ${i}`, attachmentNames: [], createdAt: 1 },
        { id: `a${i}`, role: 'assistant', content: `answer ${i}`, reasoning: '', status: 'done', error: null, stats: null, createdAt: 1 },
      ]).flat();
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: { tools: false, internet: { on: true, searchUrl: 'http://127.0.0.1:8888' } },
          conversations: [{ id: 'c', title: 'API chat', createdAt: 1, updatedAt: 1, model: 'api:gpt-4.1-mini', effort: 'medium', speed: 'balanced', messages }],
        }),
      );
      const fetchMock = mockFetch(
        (_u, init) => {
          const summary = String(JSON.parse(String(init?.body)).messages[0]?.content ?? '').startsWith('You compress');
          return sseResponse([delta(summary ? 'summed' : 'sent'), FINISH, DONE]);
        },
        () => new Response(JSON.stringify({ data: [{ id: 'qwen', context_length: 8192 }] }), { status: 200 }),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      fireEvent.click(await screen.findByRole('button', { name: 'Compact chat' }));
      expect(await screen.findByText(/Compacted:/)).toBeTruthy();
      expect(bodyOf(fetchMock, 0).model).toBe('api:gpt-4.1-mini');
      typeAndSend('next');
      expect(await screen.findByText('sent')).toBeTruthy();
      expect(bodyOf(fetchMock, 1).model).toBe('api:gpt-4.1-mini');
    });

    it('lets a chat saved on a delisted API model switch to the only local model while internet is on', async () => {
      const fetchMock = mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () => new Response(JSON.stringify({ data: [{ id: 'qwen', context_length: 8192 }] }), { status: 200 }),
      );
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: { tools: false, internet: { on: true, searchUrl: 'http://127.0.0.1:8888' } },
          conversations: [{ id: 'c', title: 'API chat', createdAt: 1, updatedAt: 1, model: 'api:gpt-4.1-mini', effort: 'medium', speed: 'balanced', messages: [] }],
        }),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      expect(screen.getByText('Internet on')).toBeTruthy();
      const select = (await screen.findByLabelText('Model for this chat')) as HTMLSelectElement;
      expect(select.value).toBe('');
      expect([...select.options].some((o) => o.value === 'qwen')).toBe(true);
      expect([...select.options].some((o) => o.textContent === 'This API model is unavailable')).toBe(true);
      fireEvent.change(select, { target: { value: 'qwen' } });
      await act(async () => undefined);
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].model).toBe('qwen');
      typeAndSend('after');
      await waitFor(() => expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(1));
      expect(bodyOf(fetchMock, 0).model).toBe('qwen');
    });

    it('does not show the first local model as selected when a saved API model has left a longer catalog', async () => {
      mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'llama', context_length: 8192 },
              ],
            }),
            { status: 200 },
          ),
      );
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: { tools: false, internet: { on: true, searchUrl: 'http://127.0.0.1:8888' } },
          conversations: [{ id: 'c', title: 'API chat', createdAt: 1, updatedAt: 1, model: 'api:gpt-4.1-mini', effort: 'medium', speed: 'balanced', messages: [] }],
        }),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      const select = (await screen.findByLabelText('Model for this chat')) as HTMLSelectElement;
      expect(select.value).toBe('');
      expect(select.value).not.toBe('qwen');
      expect([...select.options].some((o) => o.textContent === 'This API model is unavailable')).toBe(true);
    });

    it('still offers the local model when internet is off and the saved model is an API id', async () => {
      mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'api:gpt-4.1-mini', context_length: 128000, kevin: { source: 'api' } },
              ],
            }),
            { status: 200 },
          ),
      );
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: {},
          conversations: [{ id: 'c', title: 'API chat', createdAt: 1, updatedAt: 1, model: 'api:gpt-4.1-mini', effort: 'medium', speed: 'balanced', messages: [] }],
        }),
      );
      renderApp();
      await screen.findByText('Model: qwen');
      const select = (await screen.findByLabelText('Model for this chat')) as HTMLSelectElement;
      expect(select.value).toBe('');
      expect([...select.options].some((o) => o.value === 'qwen')).toBe(true);
      expect([...select.options].some((o) => o.value.startsWith('api:'))).toBe(false);
      expect(screen.getByText('Turn on internet in Settings to use an API model.')).toBeTruthy();
      fireEvent.change(select, { target: { value: 'qwen' } });
      await act(async () => undefined);
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].model).toBe('qwen');
      expect(screen.queryByText('Turn on internet in Settings to use an API model.')).toBeNull();
    });

    it('does not clear a compaction failure, and hides Retry and Regenerate, while an API chat is offline', async () => {
      const turn = (i: number) => [
        { id: `u${i}`, role: 'user', content: `question ${i}`, typed: `question ${i}`, attachmentNames: [], createdAt: 1 },
        { id: `a${i}`, role: 'assistant', content: `answer ${i}`, reasoning: '', status: 'done', error: null, stats: null, createdAt: 1 },
      ];
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'c',
          settings: { tools: false, internet: { on: true, searchUrl: 'http://127.0.0.1:8888' } },
          conversations: [{
            id: 'c',
            title: 'API chat',
            createdAt: 1,
            updatedAt: 1,
            model: 'api:gpt-4.1-mini',
            effort: 'medium',
            speed: 'balanced',
            messages: [...turn(0), ...turn(1), ...turn(2), ...turn(3)],
          }],
        }),
      );
      const fetchMock = mockFetch(
        (_u, init) => {
          const summary = String(JSON.parse(String(init?.body)).messages[0].content).startsWith('You compress');
          return summary ? sseResponse([FINISH, DONE]) : sseResponse([delta('ok'), FINISH, DONE]);
        },
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'api:gpt-4.1-mini', context_length: 128000, kevin: { source: 'api' } },
              ],
            }),
            { status: 200 },
          ),
      );
      renderApp();
      fireEvent.click(await screen.findByRole('button', { name: 'Compact chat' }));
      expect(await screen.findByText(/The chat was not compacted/)).toBeTruthy();
      const completions = () => fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions')).length;
      const before = completions();
      fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
      fireEvent.click(await screen.findByLabelText('Allow the tools to use the internet'));
      fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
      const compact = screen.getByRole('button', { name: 'Compact chat' }) as HTMLButtonElement;
      expect(compact.disabled).toBe(true);
      fireEvent.click(compact);
      expect(screen.getByText(/The chat was not compacted/)).toBeTruthy();
      expect(completions()).toBe(before);
      expect(within(screen.getByRole('log')).queryByRole('button', { name: 'Retry' })).toBeNull();
    });

    it('offers neither Retry nor Regenerate while an API chat is offline', async () => {
      const user = (id: string, text: string) => ({ id, role: 'user', content: text, typed: text, attachmentNames: [], createdAt: 1 });
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          version: 1,
          activeId: 'err',
          settings: { tools: false },
          conversations: [
            {
              id: 'err',
              title: 'Failed reply',
              createdAt: 1,
              updatedAt: 2,
              model: 'api:gpt-4.1-mini',
              effort: 'medium',
              speed: 'balanced',
              messages: [
                user('u', 'hello'),
                { id: 'a', role: 'assistant', content: '', reasoning: '', status: 'error', error: { code: null, message: 'down', status: 0 }, stats: null, createdAt: 1 },
              ],
            },
            {
              id: 'ask',
              title: 'Open question',
              createdAt: 1,
              updatedAt: 1,
              model: 'api:gpt-4.1-mini',
              effort: 'medium',
              speed: 'balanced',
              messages: [user('u2', 'still waiting')],
            },
          ],
        }),
      );
      mockFetch(
        () => sseResponse([delta('ok'), FINISH, DONE]),
        () =>
          new Response(
            JSON.stringify({
              data: [
                { id: 'qwen', context_length: 8192 },
                { id: 'api:gpt-4.1-mini', context_length: 128000, kevin: { source: 'api' } },
              ],
            }),
            { status: 200 },
          ),
      );
      renderApp();
      await screen.findByText('Could not reach the server.');
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: /^Open question/ }));
      expect(await screen.findByText('still waiting')).toBeTruthy();
      expect(screen.queryByRole('button', { name: 'Regenerate' })).toBeNull();
    });
  });

  describe('compacting', () => {
    const SUMMARY_TEXT = 'The user asked about apples and pears.';
    const PAD = ' lorem ipsum dolor sit amet';
    /** A saved chat of `count` turns; the second reply was stopped part way. */
    function seed(count: number, model: string | null = null) {
      const messages = Array.from({ length: count }, (_, i) => [
        { id: `u${i}`, role: 'user', content: `question ${i}${PAD}`, typed: `question ${i}${PAD}`, attachmentNames: [], createdAt: 1 },
        { id: `a${i}`, role: 'assistant', content: i === 1 ? `partial answ${PAD}` : `answer ${i}${PAD}`, reasoning: '', status: i === 1 ? 'stopped' : 'done', error: null, stats: null, createdAt: 1 },
      ]).flat();
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ version: 1, activeId: 'c', settings: {}, conversations: [{ id: 'c', title: 'Fruit', createdAt: 1, updatedAt: 1, model, effort: 'medium', speed: 'balanced', messages }] }),
      );
    }
    const isSummary = (init?: RequestInit) => String(JSON.parse(String(init?.body)).messages[0].content).startsWith('You compress');
    const reply = (init: RequestInit | undefined, text = 'ok') =>
      isSummary(init) ? sseResponse([delta(SUMMARY_TEXT), FINISH, DONE]) : sseResponse([delta(text), FINISH, DONE]);

    it('the Compact button replaces older turns with a summary, keeps the last two turns and the old messages on screen', async () => {
      seed(4);
      const fetchMock = mockFetch((_u, init) => reply(init));
      renderApp();
      fireEvent.click(await screen.findByRole('button', { name: 'Compact chat' }));
      expect(await screen.findByText('Compacted: 4 earlier messages replaced by a summary')).toBeTruthy();
      const summaryBody = bodyOf(fetchMock, 0);
      expect(summaryBody.messages[1].content).toContain('question 0');
      // The stopped partial reply is in what was summarised, marked as stopped, never dropped silently.
      expect(summaryBody.messages[1].content).toContain('partial answ lorem');
      expect(summaryBody.messages[1].content).toContain('[this reply was stopped by the user before it ended]');
      // Nothing is removed from the saved chat.
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages;
      expect(saved).toHaveLength(9);
      expect(saved[4]).toMatchObject({ role: 'summary', content: SUMMARY_TEXT, covered: 4, auto: false });
      expect(screen.getByText(`question 0${PAD}`)).toBeTruthy();

      typeAndSend('next');
      await waitFor(() => expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(2));
      const body = bodyOf(fetchMock, 1);
      expect(body.messages[0]).toMatchObject({ role: 'system' });
      expect(body.messages[0].content).toContain(SUMMARY_TEXT);
      expect(body.messages.slice(1).map((m: { content: string }) => m.content)).toEqual([`question 2${PAD}`, `answer 2${PAD}`, `question 3${PAD}`, `answer 3${PAD}`, 'next']);
    });

    it('is off when there is little to compact or a reply is streaming', async () => {
      seed(2);
      mockFetch((_u, init) => heldReply(init));
      renderApp();
      expect((await screen.findByRole('button', { name: 'Compact chat' })).hasAttribute('disabled')).toBe(true);
    });

    it('compacts by itself before sending when the next request would fill the context', async () => {
      seed(4);
      const fetchMock = mockFetch(
        (_u, init) => reply(init, 'sure'),
        () => modelsResponse({ context_length: 100 }),
      );
      renderApp();
      await screen.findByText('Context: 100 tokens');
      typeAndSend('x');
      expect(await screen.findByText('sure')).toBeTruthy();
      const chats = fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'));
      expect(chats).toHaveLength(2);
      expect(isSummary(chats[0]?.[1])).toBe(true);
      expect(bodyOf(fetchMock, 1).messages[0].content).toContain(SUMMARY_TEXT);
      expect(screen.getByText('Compacted: 4 earlier messages replaced by a summary')).toBeTruthy();
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages;
      expect(saved.find((m: { role: string }) => m.role === 'summary')).toMatchObject({ auto: true });
    });

    it('does not compact by itself while the chat fits, or when the server gives no context length', async () => {
      seed(4);
      const fetchMock = mockFetch((_u, init) => reply(init, 'fine'));
      renderApp();
      await screen.findByText('Model: qwen3.5-4b');
      typeAndSend('x');
      await screen.findByText('fine');
      expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(1);
    });

    it('keeps every message and says why when the summary fails, then still sends', async () => {
      seed(4);
      const fetchMock = mockFetch(
        (_u, init) => (isSummary(init) ? sseResponse([FINISH, DONE]) : sseResponse([delta('sure'), FINISH, DONE])),
        () => modelsResponse({ context_length: 100 }),
      );
      renderApp();
      await screen.findByText('Context: 100 tokens');
      typeAndSend('x');
      expect(await screen.findByText('sure')).toBeTruthy();
      expect(screen.getByText('The chat was not compacted: The model wrote no summary.')).toBeTruthy();
      // A failed compaction can be retried from its message.
      expect(within(screen.getByText(/The chat was not compacted/)).getByRole('button', { name: 'Retry' })).toBeTruthy();
      expect(screen.queryByText(/Compacted:/)).toBeNull();
      expect(bodyOf(fetchMock, 1).messages).toHaveLength(9);
    });

    it('keeps the failed-compaction banner and its Retry with the chat that failed', async () => {
      seed(4);
      mockFetch(
        (_u, init) => (isSummary(init) ? sseResponse([FINISH, DONE]) : sseResponse([delta('sure'), FINISH, DONE])),
        () => modelsResponse({ context_length: 100 }),
      );
      renderApp();
      await screen.findByText('Context: 100 tokens');
      typeAndSend('x');
      await screen.findByText('The chat was not compacted: The model wrote no summary.');
      await screen.findByText('sure');
      fireEvent.click(screen.getByRole('button', { name: 'New chat' }));
      expect(screen.queryByText(/The chat was not compacted/)).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: /^Fruit/ }));
      expect(screen.getByText(/The chat was not compacted/)).toBeTruthy();
    });

    it('does not compact by itself when Auto compact is off, but the button still does, and the choice is kept', async () => {
      seed(4);
      const fetchMock = mockFetch(
        (_u, init) => reply(init, 'sure'),
        () => modelsResponse({ context_length: 100 }),
      );
      renderApp();
      await screen.findByText('Context: 100 tokens');
      const auto = screen.getByRole('checkbox', { name: 'Auto compact' }) as HTMLInputElement;
      expect(auto.checked).toBe(true);
      expect(document.getElementById('compact-hint')?.textContent).toContain('reaches 80% of the context');
      fireEvent.click(auto);
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings.autoCompact).toBe(false);
      expect(document.getElementById('compact-hint')?.textContent).toMatch(/^Manual: nothing is summarised/);
      // Past 80% of the window the automatic mode would summarise first; here the chat is sent whole.
      typeAndSend('x');
      expect(await screen.findByText('sure')).toBeTruthy();
      const chats = fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'));
      expect(chats).toHaveLength(1);
      expect(isSummary(chats[0]?.[1])).toBe(false);
      expect(bodyOf(fetchMock, 0).messages).toHaveLength(9);
      expect(screen.queryByText(/Compacted:/)).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Compact chat' }));
      expect(await screen.findByText('Compacted: 6 earlier messages replaced by a summary')).toBeTruthy();
      expect(screen.getByText('Compacted: 6 earlier messages replaced by a summary').closest('details')?.textContent).toContain('Made with the Compact button.');
    });

    it('stopping while it summarises leaves the chat as it was', async () => {
      seed(4);
      mockFetch((_u, init) => heldReply(init));
      renderApp();
      fireEvent.click(await screen.findByRole('button', { name: 'Compact chat' }));
      fireEvent.click(await screen.findByRole('button', { name: 'Stop' }));
      await waitFor(() => expect((screen.getByRole('button', { name: 'Compact chat' }) as HTMLButtonElement).disabled).toBe(false));
      expect(screen.queryByText(/Compacted:/)).toBeNull();
      expect(screen.queryByRole('alert')).toBeNull();
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages).toHaveLength(8);
    });

    it('is in Spanish', async () => {
      seed(4);
      mockFetch((_u, init) => reply(init));
      renderApp(['es-ES']);
      fireEvent.click(await screen.findByRole('button', { name: 'Compactar chat' }));
      expect(await screen.findByText('Compactado: 4 mensajes anteriores sustituidos por un resumen')).toBeTruthy();
    });
  });

  describe('tools', () => {
    function enableTools(maxSteps = 8) {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, activeId: null, conversations: [], settings: { tools: true, maxSteps } }));
    }
    const asks = (id = 'c1', expr = '6*7') => sseResponse([toolCallDelta(id, 'calculator', JSON.stringify({ expression: expr })), FINISH_TOOLS, DONE]);

    it('runs the tool the model asks for, shows a collapsible trace and sends the result back', async () => {
      enableTools();
      let n = 0;
      const fetchMock = mockFetch(() => (++n === 1 ? asks() : sseResponse([delta('It is 42.'), FINISH, DONE])));
      renderApp();
      typeAndSend('what is 6*7?');
      expect(await screen.findByText('It is 42.')).toBeTruthy();
      const summary = screen.getByText('Tool calls: calculator');
      const trace = summary.closest('details') as HTMLDetailsElement;
      expect(trace.open).toBe(false);
      expect(within(trace).getByText('{"expression":"6*7"}')).toBeTruthy();
      expect(within(trace).getByText('42')).toBeTruthy();
      expect(bodyOf(fetchMock, 0)).toMatchObject({ tool_choice: 'auto', tools: [{ function: { name: 'calculator' } }, { function: { name: 'current_time' } }] });
      expect(bodyOf(fetchMock, 1).messages.slice(-2)).toMatchObject([{ role: 'assistant', content: null, tool_calls: [{ id: 'c1' }] }, { role: 'tool', tool_call_id: 'c1', content: '42' }]);
      await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations[0].messages;
      expect(saved.map((m: { role: string }) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
      // The next question re-sends the whole exchange, calls and results included.
      await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
      typeAndSend('thanks');
      await waitFor(() => expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(3));
      expect(bodyOf(fetchMock, 2).messages.map((m: { role: string }) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'user']);
    });

    it('compacts between steps when the server’s own count says the context is nearly full', async () => {
      const turns = Array.from({ length: 4 }, (_, i) => [
        { id: `u${i}`, role: 'user', content: `q${i}`, typed: `q${i}`, attachmentNames: [], createdAt: 1 },
        { id: `a${i}`, role: 'assistant', content: `a${i}`, reasoning: '', status: 'done', error: null, stats: null, createdAt: 1 },
      ]).flat();
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ version: 1, activeId: 'c', settings: { tools: true }, conversations: [{ id: 'c', title: 't', createdAt: 1, updatedAt: 1, model: null, messages: turns }] }),
      );
      const usage = `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 90, completion_tokens: 5 } })}\n\n`;
      let n = 0;
      const fetchMock = mockFetch(
        (_u, init) => {
          const system = String(JSON.parse(String(init?.body)).messages[0].content);
          if (system.startsWith('You compress')) return sseResponse([delta('SUM'), FINISH, DONE]);
          return ++n === 1
            ? sseResponse([toolCallDelta('c1', 'calculator', '{"expression":"6*7"}'), FINISH_TOOLS, usage, DONE])
            : sseResponse([delta('It is 42.'), FINISH, DONE]);
        },
        () => modelsResponse({ context_length: 100 }),
      );
      renderApp();
      await screen.findByText('Context: 100 tokens');
      typeAndSend('6*7?');
      expect(await screen.findByText('It is 42.')).toBeTruthy();
      expect(screen.getByText('Compacted: 6 earlier messages replaced by a summary')).toBeTruthy();
      const bodies = fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions')).map((c) => JSON.parse(String(c[1]?.body)));
      expect(bodies).toHaveLength(3);
      expect(String(bodies[1].messages[0].content)).toContain('You compress');
      expect(String(bodies[2].messages[0].content)).toContain('SUM');
      expect(bodies[2].messages.slice(-2).map((m: { role: string }) => m.role)).toEqual(['assistant', 'tool']);
      expect(JSON.stringify(bodies[2].messages)).not.toContain('q0');
    });

    it('stops at the step cap with a note, and the last request forbids tool calls', async () => {
      enableTools(2);
      const fetchMock = mockFetch(() => asks());
      renderApp();
      typeAndSend('loop');
      expect(await screen.findByText('Stopped at the limit of 2 steps; the tool calls above were not run.')).toBeTruthy();
      const chats = fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'));
      expect(chats).toHaveLength(2);
      expect(bodyOf(fetchMock, 1).tool_choice).toBe('none');
      expect(screen.getByText('Not run')).toBeTruthy();
      expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy();
    });

    it('can be stopped with the Stop button between the steps of a long run', async () => {
      enableTools();
      let n = 0;
      mockFetch((_u, init) => (++n === 1 ? asks() : heldReply(init)));
      renderApp();
      typeAndSend('go');
      await screen.findByText('partial');
      fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
      expect(await screen.findByText('Stopped.')).toBeTruthy();
      expect(screen.getByText('Tool calls: calculator')).toBeTruthy();
      expect(n).toBe(2);
    });

    it('does not offer tools unless they are turned on in Settings, and the cap is set there', async () => {
      toolsOff();
      const fetchMock = mockFetch(() => sseResponse([delta('hi'), FINISH, DONE]));
      renderApp();
      typeAndSend('x');
      await screen.findByText('hi');
      expect(bodyOf(fetchMock, 0)).not.toHaveProperty('tools');
      fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
      const box = screen.getByLabelText('Let the model use tools') as HTMLInputElement;
      const steps = screen.getByLabelText('Most steps per message') as HTMLInputElement;
      expect(box.checked).toBe(false);
      expect(steps.disabled).toBe(true);
      fireEvent.click(box);
      expect(steps.disabled).toBe(false);
      expect(steps.value).toBe('20');
      fireEvent.change(steps, { target: { value: '3' } });
      fireEvent.change(steps, { target: { value: '99' } });
      expect(steps.value).toBe('3');
      await waitFor(() => expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').settings).toMatchObject({ tools: true, maxSteps: 3 }));
    });

    it('shows a rejected tool request in the user’s language', async () => {
      enableTools();
      mockFetch(() => new Response(JSON.stringify({ error: { message: 'tools must be an array', type: 'invalid_request_error', code: 'invalid_tools' } }), { status: 400 }));
      renderApp(['es-ES']);
      const box = screen.getByLabelText('Mensaje');
      fireEvent.change(box, { target: { value: 'hola' } });
      fireEvent.keyDown(box, { key: 'Enter' });
      expect((await screen.findByRole('alert')).textContent).toBe('El servidor rechazó la petición de herramientas: tools must be an array');
    });

    it('labels the trace in Spanish and has no accessibility violations', async () => {
      enableTools();
      let n = 0;
      mockFetch(() => (++n === 1 ? asks() : sseResponse([delta('Son 42.'), FINISH, DONE])));
      const { container } = renderApp(['es-ES']);
      const box = screen.getByLabelText('Mensaje');
      fireEvent.change(box, { target: { value: 'cuánto es' } });
      fireEvent.keyDown(box, { key: 'Enter' });
      await screen.findByText('Son 42.');
      expect(screen.getByText('Llamadas a herramientas: calculator')).toBeTruthy();
      expect(await axeViolations(container)).toEqual([]);
    });
  });

  it('re-sends the previous answer exactly as received', async () => {
    const fetchMock = mockFetch(() => sseResponse([delta('A *b*\n\n'), delta('`c`'), FINISH, DONE]));
    renderApp();
    typeAndSend('one');
    await screen.findByText('c');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    typeAndSend('two');
    await waitFor(() => expect(fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/completions'))).toHaveLength(2));
    expect(bodyOf(fetchMock, 1).messages).toEqual([
      { role: 'user', content: 'one' },
      { role: 'assistant', content: 'A *b*\n\n`c`' },
      { role: 'user', content: 'two' },
    ]);
  });

  it('stops a reply with the Stop button and with Esc', async () => {
    mockFetch((_url, init) => heldReply(init));
    renderApp();
    typeAndSend('long one');
    await screen.findByText('partial');
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    expect(await screen.findByText('Stopped.')).toBeTruthy();

    typeAndSend('again');
    await waitFor(() => expect(screen.getAllByText('partial')).toHaveLength(2));
    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => expect(screen.getAllByText('Stopped.')).toHaveLength(2));
  });

  it('shows a server error localized by its code', async () => {
    const body = { error: { message: 'image too large', type: 'invalid_request_error', code: 'image_too_large' } };
    mockFetch(() => new Response(JSON.stringify(body), { status: 400 }));
    renderApp(['es-ES']);
    const box = screen.getByLabelText('Mensaje');
    fireEvent.change(box, { target: { value: 'hola' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    expect((await screen.findByRole('alert')).textContent).toBe('Una imagen es demasiado grande para el servidor.');
  });

  it('uses the catalog for a context overflow instead of the server sentence', async () => {
    const body = {
      error: {
        message: 'the prompt is 80 tokens and does not fit the 64-token context',
        type: 'invalid_request_error',
        code: 'context_length_exceeded',
      },
    };
    mockFetch(() => new Response(JSON.stringify(body), { status: 400 }));
    renderApp(['es-ES']);
    const box = screen.getByLabelText('Mensaje');
    fireEvent.change(box, { target: { value: 'hola' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toBe('La conversación ya no cabe en el contexto del modelo. Empieza un chat nuevo o envía menos.');
    expect(alert.textContent).not.toContain('does not fit');
  });

  it('uses the English catalog for the same context overflow', async () => {
    const body = {
      error: {
        message: 'the prompt is 80 tokens and does not fit the 64-token context',
        type: 'invalid_request_error',
        code: 'context_length_exceeded',
      },
    };
    mockFetch(() => new Response(JSON.stringify(body), { status: 400 }));
    renderApp();
    typeAndSend('hi');
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toBe('The conversation no longer fits the model’s context. Start a new chat or send less.');
    expect(alert.textContent).not.toContain('does not fit');
  });

  it('localizes a failed model start with the catalog', async () => {
    mockFetch((url) => {
      if (String(url).endsWith('/control/serve')) {
        return new Response(JSON.stringify({ ok: false, code: 'start_failed', error: 'lm-serve did not become healthy in time' }), { status: 502 });
      }
      return new Response('no', { status: 500 });
    });
    renderApp(['es-ES']);
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    fireEvent.click(await screen.findByRole('button', { name: 'Ajustes' }));
    fireEvent.click(screen.getByRole('button', { name: /^Arrancar Qwen3\.5-4B(?! Uncensored)(?! sin censura)/ }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toBe('No se pudo arrancar el modelo en el servidor.');
    expect(alert.textContent).not.toContain('healthy');
  });

  it('shows the server message for an unknown error code', async () => {
    mockFetch(() => new Response(JSON.stringify({ error: { message: 'tools are not supported', type: 'invalid_request_error' } }), { status: 400 }));
    renderApp();
    typeAndSend('x');
    expect((await screen.findByRole('alert')).textContent).toBe('The server answered 400: tools are not supported');
  });

  it('saves the sent message before the reply finishes', async () => {
    mockFetch((_url, init) => heldReply(init));
    renderApp();
    typeAndSend('keep me');
    await screen.findByText('partial');
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}');
    expect(saved.conversations[0].messages.map((m: { typed?: string }) => m.typed)).toEqual(['keep me']);
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
    await screen.findByText('Stopped.');
  });

  it('localizes proxy errors and errors sent inside a stream', async () => {
    let call = 0;
    mockFetch(() => {
      call += 1;
      return call === 1
        ? new Response(JSON.stringify({ error: { message: 'lm-serve is not reachable', type: 'proxy_error', code: 'upstream_unreachable' } }), { status: 502 })
        : sseResponse([delta('a'), 'data: {"error":{"message":"generation failed","type":"server_error","code":null}}\n\n']);
    });
    renderApp(['es']);
    const box = screen.getByLabelText('Mensaje');
    fireEvent.change(box, { target: { value: 'uno' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    expect((await screen.findByRole('alert')).textContent).toBe('El proxy no puede conectar con lm-serve. ¿Está en marcha?');
    await screen.findByRole('button', { name: 'Enviar' });
    fireEvent.change(box, { target: { value: 'dos' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    await waitFor(() => expect(screen.getAllByRole('alert')).toHaveLength(2));
    expect(screen.getAllByRole('alert')[1]?.textContent).toBe('El servidor detuvo la respuesta con un error: generation failed');
  });

  it('attaches two files that share a name', async () => {
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    const files = [new File(['one'], 'notes.txt'), new File(['two'], 'notes.txt')];
    fireEvent.change(screen.getByTestId('file-input'), { target: { files } });
    const list = await screen.findByRole('list', { name: 'Attachments' });
    await waitFor(() => expect(within(list).getAllByText('notes.txt')).toHaveLength(2));
    expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('renders raw HTML in a reply as text', async () => {
    mockFetch(() => sseResponse([delta('<script>alert(1)</script> and <b>bold</b>'), FINISH, DONE]));
    const { container } = renderApp();
    typeAndSend('xss');
    expect(await screen.findByText(/<script>alert\(1\)<\/script>/)).toBeTruthy();
    expect(container.querySelector('.md script, .md b')).toBeNull();
  });

  it('refuses a file it cannot read', async () => {
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    const input = screen.getByTestId('file-input');
    fireEvent.change(input, { target: { files: [new File(['x'], 'song.mp3', { type: 'audio/mpeg' })] } });
    expect((await screen.findByRole('alert')).textContent).toContain('song.mp3: this kind of file is not supported.');
    fireEvent.change(input, { target: { files: [new File(['a\u0000b'], 'data.txt', { type: 'text/plain' })] } });
    expect((await screen.findByRole('alert')).textContent).toContain('data.txt: not a text file.');
  });

  it('attaches a text file as a fenced block with an estimate', async () => {
    const fetchMock = mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
    renderApp();
    fireEvent.change(screen.getByTestId('file-input'), { target: { files: [new File(['print(1)\n'], 'a.py')] } });
    const list = await screen.findByRole('list', { name: 'Attachments' });
    expect(within(list).getByText('a.py')).toBeTruthy();
    expect(within(list).getByText(/tokens \(estimate\)/)).toBeTruthy();
    // Before sending: the file's text can be opened from its row.
    const before = within(list).getByText('Preview a.py').closest('details') as HTMLDetailsElement;
    expect(before.open).toBe(false);
    expect(before.querySelector('pre')?.textContent).toBe('print(1)\n');
    typeAndSend('explain');
    await screen.findByText('ok');
    expect(bodyOf(fetchMock, 0).messages[0].content).toBe('a.py\n```python\nprint(1)\n```\n\nexplain');
    expect(screen.getByText('Attached: a.py')).toBeTruthy();
    // After sending: the same text, as it was sent, without what was typed.
    const after = screen.getByText('Preview the attached files as sent').closest('details') as HTMLDetailsElement;
    expect(after.querySelector('pre')?.textContent).toBe('a.py\n```python\nprint(1)\n```');
  });

  it('disables image upload and says why when the server does not report vision', async () => {
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    const button = screen.getByRole('button', { name: 'Attach image' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(button.getAttribute('aria-describedby')).toBe('image-reason');
    expect(document.getElementById('image-reason')?.textContent).toBe('Images: off, because this server does not say whether it can read them.');
  });

  it('disables image upload when vision is unavailable', async () => {
    mockFetch(() => sseResponse([FINISH]), () => modelsResponse({ capabilities: { vision: { status: 'unavailable' } } }));
    renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    const button = screen.getByRole('button', { name: 'Attach image' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(document.getElementById('image-reason')?.textContent).toBe('Images: this model cannot read images.');
    // The reason is for screen readers: nothing about images is written on screen.
    expect(document.getElementById('image-reason')?.className).toBe('sr-only');
  });

  it('enables image upload when the server reports vision ok', async () => {
    mockFetch(() => sseResponse([FINISH]), () => modelsResponse({ context_length: 8192, capabilities: { vision: { status: 'ok', max_pixels: 1048576, pixels_per_token: 1024 } } }));
    renderApp();
    await screen.findByText(/Context: 8,192 tokens/);
    await waitFor(() => expect((screen.getByRole('button', { name: 'Attach image' }) as HTMLButtonElement).disabled).toBe(false));
    // Working vision needs no label: the enabled button says it.
    expect(screen.queryByText(/Images: available/)).toBeNull();
    expect(document.getElementById('image-reason')).toBeNull();
  });

  it('refuses to send what would overflow the context', async () => {
    mockFetch(() => sseResponse([FINISH]), () => modelsResponse({ context_length: 10 }));
    renderApp();
    await screen.findByText(/Context: 10 tokens/);
    fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'x'.repeat(100) } });
    expect((await screen.findByRole('alert')).textContent).toContain('the context holds 10');
    expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('shows when the server is unreachable and retries', async () => {
    let up = false;
    mockFetch(() => sseResponse([FINISH]), () => (up ? modelsResponse() : Promise.reject(new TypeError('down')) as unknown as Response));
    renderApp();
    expect(await screen.findByText('Could not reach the server.')).toBeTruthy();
    // A stopped server can be started from the header, without opening Settings.
    expect(screen.getByRole('button', { name: 'Start a model' })).toBeTruthy();
    up = true;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Model: qwen3.5-4b')).toBeTruthy();
  });

  it('deleting a chat is quiet when the server has no reset endpoint, and names the status when the reset fails', async () => {
    let reset = 404;
    mockFetch((url) => (url.endsWith('/v1/chat/reset') ? new Response('{}', { status: reset }) : sseResponse([delta('ok'), FINISH, DONE])));
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    typeAndSend('one');
    await screen.findByText('ok');
    const nav = screen.getByRole('navigation', { name: 'Conversations' });
    fireEvent.click(within(nav).getByRole('button', { name: 'Delete “one”' }));
    await act(async () => {});
    // llama-server has no /v1/chat/reset: that is not "could not reach the server".
    expect(screen.queryByRole('alert')).toBeNull();
    reset = 500;
    typeAndSend('two');
    await screen.findByText('ok');
    fireEvent.click(within(nav).getByRole('button', { name: 'Delete “two”' }));
    expect((await screen.findByRole('alert')).textContent).toContain('500');
    expect(screen.queryByText('Could not reach the server.')).toBeNull();
  });

  it('deletes a message and rewinds, then regenerates from the remaining user message', async () => {
    let n = 0;
    const fetchMock = mockFetch(() => {
      n += 1;
      return sseResponse([delta(n === 1 ? 'answer one' : n === 2 ? 'answer next' : 'answer two'), FINISH, DONE]);
    });
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    typeAndSend('first');
    await screen.findByText('answer one');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    typeAndSend('second');
    await screen.findByText('answer next');
    await waitFor(() => expect(screen.getAllByRole('article', { name: 'You' })).toHaveLength(2));
    const secondYou = screen.getAllByRole('article', { name: 'You' })[1];
    if (!secondYou) throw new Error('missing second user message');
    fireEvent.click(within(secondYou).getByRole('button', { name: 'Delete from here' }));
    expect(screen.getAllByRole('article', { name: 'You' })).toHaveLength(1);
    expect(screen.queryByText('second')).toBeNull();
    expect(screen.queryByText('answer next')).toBeNull();
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).endsWith('/v1/chat/reset') && (init as RequestInit | undefined)?.method === 'POST')).toBe(true);

    fireEvent.click(within(screen.getByRole('article', { name: 'Assistant' })).getByRole('button', { name: 'Delete from here' }));
    expect(screen.queryByRole('article', { name: 'Assistant' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Regenerate' }));
    expect(await screen.findByText('answer two')).toBeTruthy();
  });

  it('edits a message: rewinds to it after asking, puts its text back in the box, and sends the changed text', async () => {
    toolsOff();
    let n = 0;
    const fetchMock = mockFetch(() => {
      n += 1;
      return sseResponse([delta(n === 1 ? 'answer one' : n === 2 ? 'answer two' : 'answer edited'), FINISH, DONE]);
    });
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    renderApp();
    typeAndSend('first');
    await screen.findByText('answer one');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    typeAndSend('second');
    await screen.findByText('answer two');
    await waitFor(() => expect(screen.getAllByRole('article', { name: 'You' })).toHaveLength(2));
    const first = screen.getAllByRole('article', { name: 'You' })[0];
    if (!first) throw new Error('missing first user message');
    // Declining the question changes nothing.
    fireEvent.click(within(first).getByRole('button', { name: 'Edit' }));
    expect(confirm).toHaveBeenCalledTimes(1);
    expect(screen.getAllByRole('article', { name: 'You' })).toHaveLength(2);
    expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('');
    // Agreeing drops it and what came after, clears the server's state, and fills the box.
    confirm.mockReturnValue(true);
    fireEvent.click(within(first).getByRole('button', { name: 'Edit' }));
    expect(screen.queryByRole('article', { name: 'You' })).toBeNull();
    expect(screen.queryByText('answer one')).toBeNull();
    expect(screen.queryByText('answer two')).toBeNull();
    const box = screen.getByLabelText('Message') as HTMLTextAreaElement;
    expect(box.value).toBe('first');
    expect(document.activeElement).toBe(box);
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).endsWith('/v1/chat/reset') && (init as RequestInit | undefined)?.method === 'POST')).toBe(true);
    fireEvent.change(box, { target: { value: 'first, changed' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    expect(await screen.findByText('answer edited')).toBeTruthy();
    const sent = bodyOf(fetchMock, 2).messages as { role: string; content: string }[];
    expect(sent.filter((m) => m.role === 'user').map((m) => m.content)).toEqual(['first, changed']);
  });

  it('does not ask before editing the last message', async () => {
    toolsOff();
    mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    typeAndSend('only message');
    await screen.findByText('ok');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    fireEvent.click(within(screen.getByRole('article', { name: 'Assistant' })).getByRole('button', { name: 'Delete from here' }));
    expect(confirm).toHaveBeenCalledTimes(1);                                  // Delete asked; the user message is now the last one
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    expect(confirm).toHaveBeenCalledTimes(1);                                  // Edit on the last message asked nothing
    expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('only message');
    expect(screen.queryByRole('article', { name: 'You' })).toBeNull();
  });

  it('edits from an assistant reply: rewinds to the prompt that produced it', async () => {
    toolsOff();
    mockFetch(() => sseResponse([delta('answer'), FINISH, DONE]));
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    typeAndSend('prompt text');
    await screen.findByText('answer');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    // A draft already in the box must be replaced by the prior prompt.
    fireEvent.change(screen.getByLabelText('Message'), { target: { value: 'Give me the full fixed code' } });
    fireEvent.click(within(screen.getByRole('article', { name: 'Assistant' })).getByRole('button', { name: 'Edit' }));
    expect(confirm).not.toHaveBeenCalled(); // last turn: no confirm
    expect(screen.queryByRole('article', { name: 'Assistant' })).toBeNull();
    expect(screen.queryByRole('article', { name: 'You' })).toBeNull();
    expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('prompt text');
  });

  it('edits the last assistant after a summary: loads the kept user prompt', () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        version: 1, activeId: 'c', settings: { tools: false },
        conversations: [{ id: 'c', title: 'x', messages: [
          { id: 'u0', role: 'user', content: 'old', typed: 'old', attachmentNames: [], createdAt: 1 },
          { id: 'a0', role: 'assistant', content: 'old answer', reasoning: '', status: 'done', error: null, stats: null, createdAt: 2 },
          { id: 's1', role: 'summary', content: 'earlier turns', covered: 2, auto: true, createdAt: 3 },
          { id: 'u1', role: 'user', content: 'kept prompt', typed: 'kept prompt', attachmentNames: [], createdAt: 4 },
          { id: 'a1', role: 'assistant', content: 'latest answer', reasoning: '', status: 'done', error: null, stats: null, createdAt: 5 },
        ] }],
      }),
    );
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    mockFetch(() => sseResponse([DONE]));
    renderApp();
    const assistants = screen.getAllByRole('article', { name: 'Assistant' });
    fireEvent.click(within(assistants[assistants.length - 1] as HTMLElement).getByRole('button', { name: 'Edit' }));
    expect(confirm).not.toHaveBeenCalled();
    expect(screen.queryByText('latest answer')).toBeNull();
    expect(screen.getByText('old')).toBeTruthy(); // compacted history before the summary stays
    expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('kept prompt');
  });

  it('edits when typed is empty: falls back to the wire content', () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        version: 1, activeId: 'c', settings: { tools: false },
        conversations: [{ id: 'c', title: 'x', messages: [
          { id: 'u1', role: 'user', content: 'wire only prompt', typed: '', attachmentNames: [], createdAt: 1 },
          { id: 'a1', role: 'assistant', content: 'reply', reasoning: '', status: 'done', error: null, stats: null, createdAt: 2 },
        ] }],
      }),
    );
    mockFetch(() => sseResponse([DONE]));
    renderApp();
    fireEvent.click(within(screen.getByRole('article', { name: 'Assistant' })).getByRole('button', { name: 'Edit' }));
    expect((screen.getByLabelText('Message') as HTMLTextAreaElement).value).toBe('wire only prompt');
  });

  it('offers no Edit on a message that was sent with a file', () => {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        version: 1, activeId: 'c', settings: { tools: false },
        conversations: [{ id: 'c', title: 'x', messages: [
          { id: 'u1', role: 'user', content: 'see a.txt', typed: 'see', attachmentNames: ['a.txt'], createdAt: 1 },
          { id: 'u2', role: 'user', content: 'plain', typed: 'plain', attachmentNames: [], createdAt: 2 },
        ] }],
      }),
    );
    mockFetch(() => sseResponse([DONE]));
    renderApp();
    const [withFile, plain] = screen.getAllByRole('article', { name: 'You' });
    expect(within(withFile as HTMLElement).queryByRole('button', { name: 'Edit' })).toBeNull();
    expect(within(plain as HTMLElement).getByRole('button', { name: 'Edit' })).toBeTruthy();
  });

  it('renames, deletes and deletes all conversations', async () => {
    const fetchMock = mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    typeAndSend('first chat');
    await screen.findByText('ok');
    const nav = screen.getByRole('navigation', { name: 'Conversations' });
    fireEvent.click(within(nav).getByRole('button', { name: 'Rename “first chat”' }));
    fireEvent.change(within(nav).getByLabelText('Name of “first chat”'), { target: { value: 'Renamed' } });
    fireEvent.click(within(nav).getByRole('button', { name: 'Save' }));
    expect(within(nav).getByText('Renamed')).toBeTruthy();

    fireEvent.click(within(nav).getByRole('button', { name: 'New chat' }));
    typeAndSend('second chat');
    await waitFor(() => expect(within(nav).getAllByRole('listitem')).toHaveLength(2));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy());
    fireEvent.click(within(nav).getByRole('button', { name: 'Delete “Renamed”' }));
    expect(within(nav).getAllByRole('listitem')).toHaveLength(1);
    expect(fetchMock.mock.calls.some(([url, init]) => String(url).endsWith('/v1/chat/reset') && (init as RequestInit | undefined)?.method === 'POST')).toBe(true);
    fireEvent.click(within(nav).getByRole('button', { name: 'Delete all' }));
    expect(within(nav).getByText('No conversations yet.')).toBeTruthy();
    await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
    expect(JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}').conversations).toEqual([]);
  });

  it('deletes an unreadable copy from the banner', async () => {
    localStorage.setItem(STORAGE_KEY, '{"version":99,"secret":"keep-me"}');
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    const banner = screen.getByRole('alert');
    expect(banner.textContent).toContain('set aside');
    fireEvent.click(within(banner).getByRole('button', { name: 'Delete all' }));
    expect(Object.keys(localStorage).filter((k) => k.startsWith(BACKUP_KEY))).toEqual([]);
    await act(async () => undefined);   // the save is a passive effect: let it run before reading the store
    expect(localStorage.getItem(STORAGE_KEY)).not.toContain('keep-me');
  });

  it('discards a locked save so later edits can be stored', () => {
    const data = new Map<string, string>([[STORAGE_KEY, '{"version":99}']]);
    const storage = {
      get length() { return data.size; },
      key: (i: number) => [...data.keys()][i] ?? null,
      getItem: (k: string) => data.get(k) ?? null,
      setItem: (k: string, v: string) => {
        if (k.startsWith(BACKUP_KEY)) throw new DOMException('full', 'QuotaExceededError');
        data.set(k, v);
      },
      removeItem: (k: string) => { data.delete(k); },
      clear: () => { data.clear(); },
    } as Storage;
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    mockFetch(() => sseResponse([FINISH]));
    render(<App storage={storage} />);
    fireEvent.click(within(screen.getByRole('alert')).getByRole('button', { name: 'Delete all' }));
    const saved = JSON.parse(storage.getItem(STORAGE_KEY) ?? '{}') as { version?: number };
    expect(saved.version).toBe(1);
  });

  it('switches language from settings', async () => {
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    fireEvent.change(screen.getByLabelText('Language'), { target: { value: 'es' } });
    expect(await screen.findByRole('button', { name: 'Enviar' })).toBeTruthy();
    expect(document.documentElement.lang).toBe('es');
  });

  it('names the conversation toggle in full and shows a short label', () => {
    mockFetch(() => sseResponse([FINISH]));
    renderApp();
    const toggle = screen.getByRole('button', { name: 'Show conversations' });
    expect(toggle.textContent).toBe('Show');
  });

  it('inserts a line from a phone keyboard instead of sending', async () => {
    const fetchMock = mockFetch(() => sseResponse([delta('nope'), FINISH, DONE]));
    vi.stubGlobal('matchMedia', (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener() {},
      removeListener() {},
      addEventListener() {},
      removeEventListener() {},
      dispatchEvent() {
        return false;
      },
    }));
    try {
      renderApp();
      const box = screen.getByLabelText('Message') as HTMLTextAreaElement;
      expect(document.activeElement).not.toBe(box);
      expect(box.placeholder).toBe('Message');
      expect(box.getAttribute('enterkeyhint')).toBe('enter');
      fireEvent.change(box, { target: { value: 'line' } });
      fireEvent.keyDown(box, { key: 'Enter' });
      await Promise.resolve();
      expect(fetchMock.mock.calls.filter(([url]) => String(url).endsWith('/completions'))).toHaveLength(0);
      expect(box.value).toBe('line');
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('starts gemma with ctx from the header picker after confirm', async () => {
    const fetchMock = mockFetch(
      () => new Response(JSON.stringify({ ok: true, model: 'gemma', health: 'ok' }), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(true);
    renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    fireEvent.click(screen.getByRole('button', { name: /Choose model and context window/ }));
    fireEvent.click(screen.getByRole('button', { name: /^Gemma 4 E4B(?! Uncensored)/ }));
    fireEvent.click(screen.getByRole('radio', { name: '8k' }));
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    expect(confirm).toHaveBeenCalledWith('Stop the current model and start Gemma 4 E4B?');
    await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/control/serve'))).toBe(true));
    const call = fetchMock.mock.calls.find(([url]) => String(url).endsWith('/control/serve'));
    expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({ model: 'gemma', ctx: 8192 });
  });

  it('asks before replacing the running model', async () => {
    const fetchMock = mockFetch(
      () => new Response(JSON.stringify({ ok: true, model: 'gemma', health: 'ok' }), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    );
    const confirm = vi.spyOn(window, 'confirm').mockReturnValue(false);
    renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    const qwen = screen.getByRole('button', { name: /^Start Qwen3\.5-4B(?! Uncensored)/ });
    expect(qwen.getAttribute('aria-pressed')).toBe('true');
    expect(screen.getByRole('button', { name: /^Start Gemma 4 E4B(?! Uncensored)/ }).getAttribute('aria-pressed')).toBe('false');
    fireEvent.click(qwen);
    expect(confirm).toHaveBeenCalledWith('Stop the current model and start Qwen3.5-4B?');
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/control/serve'))).toBe(false);
    confirm.mockReturnValue(true);
    fireEvent.click(screen.getByRole('button', { name: /^Start Gemma 4 E4B(?! Uncensored)/ }));
    await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/control/serve'))).toBe(true));
    const call = fetchMock.mock.calls.find(([url]) => String(url).endsWith('/control/serve'));
    expect(JSON.parse(String(call?.[1]?.body)).model).toBe('gemma');
  });

  it('shows the live prompt-reading timer before the first token', async () => {
    mockFetch((_url, init) => {
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          init?.signal?.addEventListener('abort', () => controller.error(new DOMException('aborted', 'AbortError')));
        },
      });
      return new Response(stream);
    });
    renderApp();
    typeAndSend('slow');
    expect(await screen.findByText(/Reading the prompt… \d+ s/)).toBeTruthy();
    expect(within(screen.getByRole('log')).queryByText(/Reading the prompt/)).toBeNull();
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Stop' })));
  });

  it('keeps focus where it is when a reply ends', async () => {
    mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
    renderApp();
    const settings = screen.getByRole('button', { name: 'Settings' });
    settings.focus();
    typeAndSend('hi');
    await screen.findByText('ok');
    expect(document.activeElement).toBe(settings);
  });

  it('returns focus to Rename after cancelling', async () => {
    mockFetch(() => sseResponse([delta('ok'), FINISH, DONE]));
    renderApp();
    typeAndSend('first chat');
    await screen.findByText('ok');
    const nav = screen.getByRole('navigation', { name: 'Conversations' });
    const rename = within(nav).getByRole('button', { name: 'Rename “first chat”' });
    fireEvent.click(rename);
    fireEvent.click(within(nav).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(document.activeElement).toBe(within(nav).getByRole('button', { name: 'Rename “first chat”' })));
  });
});

describe('live scroll stickiness', () => {
  it('stops following while scrolled up, then follows again after Send', async () => {
    type Ctrl = { push: (chunk: string) => void; close: () => void };
    const ctrls: Ctrl[] = [];
    mockFetch((_url, init) => {
      let controller!: ReadableStreamDefaultController<Uint8Array>;
      const enc = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        start(c) {
          controller = c;
          controller.enqueue(enc.encode(delta('start')));
          init?.signal?.addEventListener('abort', () => controller.error(new DOMException('aborted', 'AbortError')));
        },
      });
      ctrls.push({
        push: (chunk) => controller.enqueue(enc.encode(chunk)),
        close: () => controller.close(),
      });
      return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
    });
    renderApp();
    typeAndSend('one');
    await screen.findByText('start');

    const log = screen.getByRole('region', { name: 'Conversation' });
    expect(log.tabIndex).toBe(0);
    let scrollTop = 0;
    Object.defineProperty(log, 'clientHeight', { configurable: true, get: () => 400 });
    Object.defineProperty(log, 'scrollHeight', { configurable: true, get: () => 2000 });
    Object.defineProperty(log, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (v: number) => {
        scrollTop = v;
      },
    });
    scrollTop = 0;
    fireEvent.scroll(log);

    const first = ctrls[0];
    if (!first) throw new Error('the first reply was never requested');
    await act(async () => {
      first.push(delta(' more'));
    });
    await screen.findByText(/more/);
    expect(scrollTop).toBe(0);

    await act(async () => {
      first.push(FINISH);
      first.push(DONE);
      first.close();
    });
    await screen.findByRole('button', { name: 'Send' });

    scrollTop = 50;
    typeAndSend('two');
    await screen.findByText('start');
    expect(ctrls).toHaveLength(2);
    // Send re-arms stickiness; the next live token may follow to the bottom.
    expect(scrollTop).toBe(2000);

    const second = ctrls[1];
    if (!second) throw new Error('the second reply was never requested');
    await act(async () => {
      second.push(FINISH);
      second.push(DONE);
      second.close();
    });
  });
});

describe('accessibility', () => {
  it('has no axe violations on the empty screen, a conversation and the settings', async () => {
    mockFetch(() => sseResponse([delta('think', 'reasoning_content'), delta('# Title\n\n```js\nx()\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |'), FINISH, USAGE, DONE]));
    const { container } = renderApp();
    await screen.findByText('Model: qwen3.5-4b');
    expect(screen.getByRole('region', { name: 'Conversation' }).tabIndex).toBe(0);
    expect(await axeViolations(container)).toEqual([]);
    typeAndSend('hello');
    await screen.findByText('Title');
    await screen.findByLabelText('Reply statistics');
    expect(await axeViolations(container)).toEqual([]);
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    expect(await axeViolations(container)).toEqual([]);
  });
});
