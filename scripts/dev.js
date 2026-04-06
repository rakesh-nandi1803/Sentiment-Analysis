const { spawn } = require("child_process");

const processes = [];

function runProcess(label, command, args) {
  const child = spawn(command, args, {
    stdio: "inherit",
    shell: false,
  });

  child.on("exit", (code) => {
    if (code && code !== 0) {
      console.error(`${label} exited with code ${code}`);
    }
  });

  processes.push(child);
  return child;
}

function stopAll() {
  for (const child of processes) {
    if (!child.killed) {
      child.kill();
    }
  }
}

process.on("SIGINT", () => {
  stopAll();
  process.exit(0);
});

process.on("SIGTERM", () => {
  stopAll();
  process.exit(0);
});

console.log("Starting API on http://127.0.0.1:8000");
console.log("Starting frontend on http://127.0.0.1:5500");

runProcess("api", "python", ["-m", "uvicorn", "api:app", "--reload"]);
runProcess("frontend", "python", ["-m", "http.server", "5500", "--directory", "frontend"]);
