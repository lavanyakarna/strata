const vscode = require('vscode');

function activate(context) {
  const cmd = vscode.commands.registerCommand('strata.explain', async () => {
    const editor = vscode.window.activeTextEditor;
    if (!editor) { vscode.window.showErrorMessage('Open a code file first.'); return; }

    const selection = editor.document.getText(editor.selection);
    const line = editor.document.lineAt(editor.selection.active.line).text;
    const snippet = (selection || line).trim().slice(0, 500);
    if (!snippet) { vscode.window.showErrorMessage('Click a line of code first.'); return; }

    const question = 'Why does this code exist? ' + snippet;

    const panel = vscode.window.createWebviewPanel('strata', 'Strata', vscode.ViewColumn.Beside, {});
    panel.webview.html = '<h3>Asking Strata…</h3>';

    try {
      const resp = await fetch('http://127.0.0.1:8000/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question, k: 6 })
      });
      const data = await resp.json();
      if (!resp.ok) { throw new Error(data.detail || 'Strata returned an error'); }
      panel.webview.html = render(data);
    } catch (err) {
      panel.webview.html = '<h3>Could not reach Strata</h3><p>' + esc(String(err)) +
        '</p><p>Start it first: <code>uvicorn app:app --port 8000</code></p>';
    }
  });
  context.subscriptions.push(cmd);
}

function esc(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function render(d) {
  let h = '<p><b>Q:</b> ' + esc(d.question) + '</p>';
  h += '<h3>' + esc(d.answer) + '</h3>';
  h += '<h4>Sources</h4><ul>';
  for (const s of d.sources || []) {
    h += '<li><a target="_blank" href="' + esc(s.url) + '">' +
         esc(String(s.sha).slice(0, 8)) + '</a> — ' + esc(s.subject) + ' (' + esc(s.date) + ')</li>';
  }
  h += '</ul>';
  return h;
}

function deactivate() {}
module.exports = { activate, deactivate };