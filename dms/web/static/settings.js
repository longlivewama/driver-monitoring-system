const test = document.getElementById("test"), result = document.getElementById("result");
test.addEventListener("click", async () => {
  test.disabled = true;
  result.className = "";
  result.textContent = "Sending...";
  try {
    const answer = await fetch("/settings/test-email", {method: "POST"}), body = await answer.json();
    result.className = body.ok ? "good" : "error";
    result.textContent = body.message || body.detail;
    if (body.ok) setTimeout(() => location.reload(), 1500); // show it in the list
  } catch {
    result.className = "error";
    result.textContent = "The app did not answer. Check that it is still running, then try again.";
  }
  test.disabled = false;
});
