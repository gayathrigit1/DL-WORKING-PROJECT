/* ==========================================================================
   Tree Nuts Image Classification — Interactive Dashboard Scripts (Chart.js)
   ========================================================================== */

document.addEventListener("DOMContentLoaded", () => {
  const menuBtn = document.getElementById("mobileMenuBtn");
  const sidebar = document.getElementById("sidebar");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
    });
  }
});

const NUT_PALETTE = [
  "#6d28d9", "#7c3aed", "#8b5cf6", "#a78bfa", "#38bdf8",
  "#0ea5e9", "#10b981", "#f59e0b", "#f472b6", "#ec4899"
];

/**
 * Render interactive Class Distribution Bar Chart (Chart.js)
 */
function renderClassDistributionChart(canvasId, classOverview) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !Array.isArray(classOverview)) return;

  const labels = classOverview.map((c) => c.class_name);
  const trainData = classOverview.map((c) => c.train);
  const validData = classOverview.map((c) => c.valid);
  const testData = classOverview.map((c) => c.test);

  new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Train",
          data: trainData,
          backgroundColor: "#7c3aed",
          borderRadius: 6,
        },
        {
          label: "Valid",
          data: validData,
          backgroundColor: "#38bdf8",
          borderRadius: 6,
        },
        {
          label: "Test",
          data: testData,
          backgroundColor: "#34d399",
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          position: "top",
          labels: { usePointStyle: true, boxWidth: 10 },
        },
        tooltip: {
          mode: "index",
          intersect: false,
          callbacks: {
            footer: (items) => {
              const sum = items.reduce((acc, item) => acc + item.parsed.y, 0);
              return `Total: ${sum} images`;
            },
          },
        },
      },
      scales: {
        x: {
          stacked: true,
          grid: { display: false },
        },
        y: {
          stacked: true,
          beginAtZero: true,
          title: { display: true, text: "Image Count" },
        },
      },
    },
  });
}

/**
 * Render Split Distribution Doughnut Chart
 */
function renderSplitDoughnutChart(canvasId, splitCounts) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !splitCounts) return;

  new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Train", "Validation", "Test"],
      datasets: [
        {
          data: [splitCounts.train || 0, splitCounts.valid || 0, splitCounts.test || 0],
          backgroundColor: ["#7c3aed", "#38bdf8", "#10b981"],
          borderWidth: 2,
          borderColor: "#ffffff",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "62%",
      plugins: {
        legend: {
          position: "bottom",
          labels: { usePointStyle: true, padding: 14 },
        },
      },
    },
  });
}

/**
 * Render Training Curves (Accuracy & Loss)
 */
function renderTrainingHistoryCharts(accCanvasId, lossCanvasId, modelsData) {
  if (!modelsData) return;

  const accCtx = document.getElementById(accCanvasId);
  const lossCtx = document.getElementById(lossCanvasId);

  const cnn = modelsData.cnn;
  const mlp = modelsData.mlp;
  const ref = cnn || mlp;
  if (!ref) return;

  const epochs = ref.history.train_acc.map((_, i) => `Epoch ${i + 1}`);

  if (accCtx) {
    const datasets = [];
    if (cnn) {
      datasets.push(
        { label: "CNN Train Acc (%)", data: cnn.history.train_acc, borderColor: "#6d28d9", backgroundColor: "#6d28d9", tension: 0.25 },
        { label: "CNN Val Acc (%)", data: cnn.history.valid_acc, borderColor: "#a78bfa", borderDash: [5, 5], tension: 0.25 }
      );
    }
    if (mlp) {
      datasets.push(
        { label: "MLP Train Acc (%)", data: mlp.history.train_acc, borderColor: "#0284c7", tension: 0.25 },
        { label: "MLP Val Acc (%)", data: mlp.history.valid_acc, borderColor: "#7dd3fc", borderDash: [5, 5], tension: 0.25 }
      );
    }
    new Chart(accCtx, {
      type: "line",
      data: { labels: epochs, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, max: 105, title: { display: true, text: "Accuracy (%)" } } },
      },
    });
  }

  if (lossCtx) {
    const datasets = [];
    if (cnn) {
      datasets.push(
        { label: "CNN Train Loss", data: cnn.history.train_loss, borderColor: "#6d28d9", tension: 0.25 },
        { label: "CNN Val Loss", data: cnn.history.valid_loss, borderColor: "#a78bfa", borderDash: [5, 5], tension: 0.25 }
      );
    }
    if (mlp) {
      datasets.push(
        { label: "MLP Train Loss", data: mlp.history.train_loss, borderColor: "#0284c7", tension: 0.25 },
        { label: "MLP Val Loss", data: mlp.history.valid_loss, borderColor: "#7dd3fc", borderDash: [5, 5], tension: 0.25 }
      );
    }
    new Chart(lossCtx, {
      type: "line",
      data: { labels: epochs, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { beginAtZero: true, title: { display: true, text: "Cross-Entropy Loss" } } },
      },
    });
  }
}

/**
 * Render Prediction Probability Distribution Bar Chart
 */
let predictChartInstance = null;
function renderPredictionChart(canvasId, probabilities) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !Array.isArray(probabilities)) return;

  if (predictChartInstance) {
    predictChartInstance.destroy();
  }

  const labels = probabilities.map((p) => p.class_name);
  const values = probabilities.map((p) => p.probability);

  predictChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Confidence (%)",
          data: values,
          backgroundColor: values.map((_, idx) => (idx === 0 ? "#6d28d9" : "#c4b5fd")),
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { beginAtZero: true, max: 100, title: { display: true, text: "Probability (%)" } },
        y: { grid: { display: false } },
      },
    },
  });
}

