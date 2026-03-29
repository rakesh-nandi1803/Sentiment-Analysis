const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const API_BASE =
    window.API_BASE_URL ||
    (window.location.port === "8000" ? "" : DEFAULT_API_BASE);

const reviewInput = document.getElementById("reviewInput");
const analyzeButton = document.getElementById("analyzeButton");
const clearButton = document.getElementById("clearButton");
const formMessage = document.getElementById("formMessage");
const emptyState = document.getElementById("emptyState");
const resultState = document.getElementById("resultState");
const predictionBadge = document.getElementById("predictionBadge");
const predictionLabel = document.getElementById("predictionLabel");
const confidenceText = document.getElementById("confidenceText");
const advisoryText = document.getElementById("advisoryText");
const processedText = document.getElementById("processedText");
const probabilityBars = document.getElementById("probabilityBars");
const apiStatus = document.getElementById("apiStatus");
const datasetRows = document.getElementById("datasetRows");
const accuracyValue = document.getElementById("accuracyValue");
const trainedAt = document.getElementById("trainedAt");
const roadmapGrid = document.getElementById("roadmapGrid");

function buildUrl(path) {
    return `${API_BASE}${path}`;
}

function setMessage(message, isError = false) {
    formMessage.textContent = message;
    formMessage.style.color = isError ? "#b64d3a" : "";
}

function setApiStatus(message, isOnline) {
    apiStatus.textContent = message;
    apiStatus.style.color = isOnline ? "#157a6e" : "#b64d3a";
}

function formatPercentage(value) {
    return `${(value * 100).toFixed(1)}%`;
}

function formatDate(value) {
    if (!value) {
        return "--";
    }

    const parsedDate = new Date(value);
    if (Number.isNaN(parsedDate.getTime())) {
        return value;
    }

    return parsedDate.toLocaleString();
}

function renderProbabilities(probabilities) {
    probabilityBars.innerHTML = "";

    Object.entries(probabilities)
        .sort((left, right) => right[1] - left[1])
        .forEach(([label, score]) => {
            const row = document.createElement("div");
            row.className = "probability-row";

            const meta = document.createElement("div");
            meta.className = "probability-meta";
            meta.innerHTML = `<span>${label}</span><span>${formatPercentage(score)}</span>`;

            const track = document.createElement("div");
            track.className = "probability-track";

            const fill = document.createElement("div");
            fill.className = "probability-fill";
            fill.style.width = `${Math.max(score * 100, 4)}%`;

            track.appendChild(fill);
            row.appendChild(meta);
            row.appendChild(track);
            probabilityBars.appendChild(row);
        });
}

function renderRoadmap(steps) {
    roadmapGrid.innerHTML = "";

    steps.forEach((step, index) => {
        const card = document.createElement("article");
        card.className = "roadmap-step";
        card.innerHTML = `
            <div class="roadmap-step-header">
                <span class="roadmap-index">${index + 1}</span>
                <span class="roadmap-status">${step.status}</span>
            </div>
            <h3>${step.title}</h3>
            <p>${step.description}</p>
        `;
        roadmapGrid.appendChild(card);
    });
}

async function loadDashboard() {
    try {
        const [healthResponse, modelInfoResponse, roadmapResponse] = await Promise.all([
            fetch(buildUrl("/health")),
            fetch(buildUrl("/model-info")),
            fetch(buildUrl("/roadmap")),
        ]);

        if (!healthResponse.ok || !modelInfoResponse.ok || !roadmapResponse.ok) {
            throw new Error("API responded with an error.");
        }

        const health = await healthResponse.json();
        const modelInfo = await modelInfoResponse.json();
        const roadmap = await roadmapResponse.json();

        setApiStatus(health.status.toUpperCase(), true);
        datasetRows.textContent = String(modelInfo.dataset_rows);
        accuracyValue.textContent = formatPercentage(modelInfo.metrics.accuracy);
        trainedAt.textContent = formatDate(modelInfo.trained_at);
        renderRoadmap(roadmap.steps);
        setMessage(`Connected to ${buildUrl("") || DEFAULT_API_BASE}`);
    } catch (error) {
        setApiStatus("Offline", false);
        renderRoadmap([
            { title: "Dataset", status: "completed", description: "CSV sentiment data is prepared locally." },
            { title: "Data Cleaning", status: "completed", description: "Text is cleaned and normalized before training." },
            { title: "Feature Extraction (TF-IDF)", status: "completed", description: "TF-IDF vectors represent each review numerically." },
            { title: "Machine Learning Model", status: "completed", description: "A classifier is trained for sentiment prediction." },
            { title: "Prediction API", status: "completed", description: "FastAPI serves predictions and model metadata." },
            { title: "Website Interface", status: "completed", description: "This page sends text to the API and shows the result." },
        ]);
        setMessage("Start the FastAPI server at http://127.0.0.1:8000 to enable live predictions.", true);
    }
}

async function analyzeSentiment() {
    const text = reviewInput.value.trim();
    if (!text) {
        setMessage("Enter some review text before running a prediction.", true);
        reviewInput.focus();
        return;
    }

    analyzeButton.disabled = true;
    analyzeButton.textContent = "Analyzing...";
    setMessage("Sending text to the prediction API...");

    try {
        const response = await fetch(buildUrl("/predict"), {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ text }),
        });

        if (!response.ok) {
            const errorPayload = await response.json().catch(() => ({}));
            throw new Error(errorPayload.detail || "Prediction failed.");
        }

        const result = await response.json();
        const isPositive = result.label.toLowerCase() === "positive";

        emptyState.hidden = true;
        resultState.hidden = false;

        predictionBadge.textContent = result.label;
        predictionBadge.className = `prediction-badge ${isPositive ? "positive" : "negative"} confidence-${result.confidence_level}`;
        predictionLabel.textContent = `${result.label} sentiment detected`;
        confidenceText.textContent = `Confidence: ${formatPercentage(result.confidence)} (${result.confidence_level})`;
        advisoryText.textContent = result.advisory;
        advisoryText.className = `advisory-text ${result.confidence_level}`;
        processedText.textContent = result.processed_text;
        renderProbabilities(result.probabilities);
        setMessage("Prediction complete.");
    } catch (error) {
        setMessage(error.message || "Unable to contact the prediction API.", true);
    } finally {
        analyzeButton.disabled = false;
        analyzeButton.textContent = "Analyze Sentiment";
    }
}

analyzeButton.addEventListener("click", analyzeSentiment);

clearButton.addEventListener("click", () => {
    reviewInput.value = "";
    emptyState.hidden = false;
    resultState.hidden = true;
    advisoryText.textContent = "";
    advisoryText.className = "advisory-text";
    setMessage(`The page uses the FastAPI backend running at ${DEFAULT_API_BASE} by default.`);
});

document.querySelectorAll(".sample-button").forEach((button) => {
    button.addEventListener("click", () => {
        reviewInput.value = button.dataset.sample || "";
        reviewInput.focus();
    });
});

reviewInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        analyzeSentiment();
    }
});

loadDashboard();
