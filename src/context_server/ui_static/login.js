{
  const form = document.getElementById('signin');
  const error = document.getElementById('error');
  form.addEventListener('submit', async event => {
    event.preventDefault();
    error.textContent = '';
    const token = document.getElementById('token').value.trim();
    try {
      const response = await fetch('/ui/login', {
        method: 'POST',
        headers: {'content-type': 'application/json'},
        body: JSON.stringify({token}),
        credentials: 'same-origin'
      });
      if (response.ok) { window.location.replace('/ui'); return; }
      const body = await response.json().catch(() => ({}));
      error.textContent = body.error || 'Sign-in failed.';
    } catch (exc) {
      error.textContent = 'The server did not answer. Is it running?';
    }
  });
}
