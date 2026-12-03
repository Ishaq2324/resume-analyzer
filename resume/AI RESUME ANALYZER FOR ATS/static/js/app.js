/* ResumeIQ Frontend Controller */

(function () {
  "use strict";

  // Mobile Sidebar Toggle
  const sidebar = document.getElementById("appSidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("sidebarToggleBtn");
  const closeBtn = document.getElementById("sidebarCloseBtn");

  function openSidebar() {
    if (sidebar) sidebar.classList.add("open");
    if (backdrop) backdrop.classList.add("show");
  }
  function closeSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("show");
  }

  if (toggleBtn) toggleBtn.addEventListener("click", openSidebar);
  if (closeBtn) closeBtn.addEventListener("click", closeSidebar);
  if (backdrop) backdrop.addEventListener("click", closeSidebar);

  // Toast helper
  window.showToast = function (message, variant = "primary") {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toastEl = document.createElement("div");
    toastEl.className = `toast align-items-center text-bg-${variant} border-0`;
    toastEl.setAttribute("role", "alert");
    toastEl.innerHTML = `
      <div class="d-flex">
        <div class="toast-body">${escapeHtml(message)}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
      </div>`;
    container.appendChild(toastEl);
    const toast = new bootstrap.Toast(toastEl, { delay: 4000 });
    toast.show();
    toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
  };

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  // =========================================================================
  // Analyze Page: Drag-and-drop, Resume Preview, Replace, Sample JD & Submit
  // =========================================================================
  const analyzeForm = document.getElementById("analyzeForm");
  if (analyzeForm) {
    const dropzone = document.getElementById("uploadDropzone");
    const fileInput = document.getElementById("resumeInput");
    const reuseSelect = document.getElementById("reuseResumeSelect");
    const previewCard = document.getElementById("resumePreviewCard");
    const previewLoading = document.getElementById("previewLoading");
    const previewFilename = document.getElementById("previewFilename");
    const previewMeta = document.getElementById("previewMeta");
    const previewText = document.getElementById("previewText");
    const previewSkills = document.getElementById("previewSkills");
    const replaceBtn = document.getElementById("replaceResumeBtn");
    const alertBox = document.getElementById("analyzeAlert");
    const submitBtn = document.getElementById("submitAnalysisBtn");
    const jdTextarea = document.getElementById("jobDescriptionInput");
    const jobTitleInput = document.getElementById("jobTitleInput");
    const sampleJdBtn = document.getElementById("loadSampleJdBtn");

    function showError(msg) {
      if (!alertBox) return;
      alertBox.className = "alert alert-danger d-flex align-items-start gap-2 mb-4";
      alertBox.innerHTML = `<i class="bi bi-exclamation-triangle-fill mt-1"></i><div>${escapeHtml(msg)}</div>`;
      alertBox.classList.remove("d-none");
    }

    function clearError() {
      if (alertBox) alertBox.classList.add("d-none");
    }

    function renderResumePreview(data) {
      if (!previewCard) return;
      previewFilename.textContent = data.filename || "Uploaded Resume";
      const metrics = data.metrics || {};
      previewMeta.textContent = `${metrics.word_count || 0} words · ${data.years_of_experience || 0} yrs est. · ${(data.sections_detected || []).length} sections`;
      previewText.textContent = data.text || "";

      previewSkills.innerHTML = "";
      (data.skills || []).slice(0, 18).forEach((skill) => {
        const span = document.createElement("span");
        span.className = "badge bg-light text-dark border me-1 mb-1";
        span.textContent = skill;
        previewSkills.appendChild(span);
      });

      if (dropzone) dropzone.classList.add("d-none");
      previewCard.classList.remove("d-none");
    }

    function resetResumeSelection() {
      if (fileInput) fileInput.value = "";
      if (reuseSelect) reuseSelect.value = "";
      if (previewCard) previewCard.classList.add("d-none");
      if (dropzone) dropzone.classList.remove("d-none");
      clearError();
    }

    async function handleFileSelection(file) {
      clearError();
      if (!file) return;

      const ext = file.name.split(".").pop().toLowerCase();
      if (!["pdf", "docx"].includes(ext)) {
        showError("Unsupported file type. Please upload a .pdf or .docx resume.");
        fileInput.value = "";
        return;
      }
      const maxBytes = parseInt(analyzeForm.dataset.maxMb || "5", 10) * 1024 * 1024;
      if (file.size > maxBytes) {
        showError(`File size exceeds ${analyzeForm.dataset.maxMb || "5"} MB limit.`);
        fileInput.value = "";
        return;
      }

      if (reuseSelect) reuseSelect.value = "";
      if (previewLoading) previewLoading.classList.remove("d-none");

      const fd = new FormData();
      fd.append("resume", file);

      try {
        const res = await fetch("/api/parse-preview", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showError(data.error || "Could not extract text from the uploaded file.");
          fileInput.value = "";
          return;
        }
        renderResumePreview(data);
        window.showToast("Resume text extracted successfully.", "success");
      } catch (err) {
        showError("Network error while parsing resume file.");
      } finally {
        if (previewLoading) previewLoading.classList.add("d-none");
      }
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
      dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
      dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
        if (e.dataTransfer && e.dataTransfer.files.length > 0) {
          const dt = new DataTransfer();
          dt.items.add(e.dataTransfer.files[0]);
          fileInput.files = dt.files;
          handleFileSelection(e.dataTransfer.files[0]);
        }
      });
      fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files[0]) {
          handleFileSelection(fileInput.files[0]);
        }
      });
    }

    if (replaceBtn) {
      replaceBtn.addEventListener("click", resetResumeSelection);
    }

    if (reuseSelect) {
      reuseSelect.addEventListener("change", async () => {
        const resumeId = reuseSelect.value;
        clearError();
        if (!resumeId) {
          resetResumeSelection();
          return;
        }
        if (fileInput) fileInput.value = "";
        if (previewLoading) previewLoading.classList.remove("d-none");
        try {
          const res = await fetch(`/api/resume/${encodeURIComponent(resumeId)}`);
          const data = await res.json();
          if (res.ok && data.ok) {
            renderResumePreview(data);
          } else {
            showError(data.error || "Could not load saved resume.");
          }
        } catch (err) {
          showError("Failed to load saved resume.");
        } finally {
          if (previewLoading) previewLoading.classList.add("d-none");
        }
      });

      // Trigger preview immediately if preselected via query string
      if (reuseSelect.value) {
        reuseSelect.dispatchEvent(new Event("change"));
      }
    }

    if (sampleJdBtn && jdTextarea) {
      sampleJdBtn.addEventListener("click", () => {
        if (jobTitleInput && !jobTitleInput.value.trim()) {
          jobTitleInput.value = "Senior Python & AI Backend Engineer";
        }
        jdTextarea.value = `Senior Python & AI Backend Engineer

Responsibilities:
- Design and build scalable REST APIs and microservices using Python, Flask, and FastAPI.
- Develop NLP and LLM-powered document processing pipelines with spaCy and OpenAI API.
- Optimize PostgreSQL and SQLite database schemas, queries, and caching with Redis.
- Containerize applications with Docker and automate CI/CD pipelines via GitHub Actions.
- Write comprehensive automated tests with Pytest and collaborate in Agile sprints.

Required Qualifications:
- Bachelor's degree in Computer Science, Software Engineering, or related technical field.
- 3+ years of professional backend engineering experience in Python.
- Strong proficiency with REST APIs, SQL, PostgreSQL, Git, and Linux.
- Hands-on experience with spaCy, OpenAI API, Docker, and Pytest.

Preferred Qualifications:
- Experience with Kubernetes, AWS, Terraform, or React.
- Familiarity with machine learning deployment and observability.`;
        window.showToast("Sample job description loaded.", "info");
      });
    }

    analyzeForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      clearError();

      const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
      const hasReuse = reuseSelect && reuseSelect.value;
      if (!hasFile && !hasReuse) {
        showError("Please upload a PDF/DOCX resume or select a saved resume.");
        return;
      }
      if (!jdTextarea || jdTextarea.value.trim().split(/\s+/).length < 10) {
        showError("Please paste a detailed job description (at least 10 words).");
        return;
      }

      const originalBtnHtml = submitBtn.innerHTML;
      submitBtn.disabled = true;
      submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2" role="status"></span>Analyzing Resume &amp; Generating ATS Report...`;

      try {
        const fd = new FormData(analyzeForm);
        const res = await fetch("/api/analyze", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showError(data.error || "Analysis failed. Please check your inputs.");
          submitBtn.disabled = false;
          submitBtn.innerHTML = originalBtnHtml;
          return;
        }
        window.location.href = data.redirect_url;
      } catch (err) {
        showError("A network error occurred while running the analysis.");
        submitBtn.disabled = false;
        submitBtn.innerHTML = originalBtnHtml;
      }
    });
  }

  // =========================================================================
  // History Page: Delete Analysis Action
  // =========================================================================
  document.querySelectorAll(".js-delete-analysis").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.analysisId;
      if (!id || !confirm("Delete this analysis record from history?")) return;
      try {
        const res = await fetch(`/api/history/${encodeURIComponent(id)}`, { method: "DELETE" });
        const data = await res.json();
        if (res.ok && data.ok) {
          const row = document.getElementById(`analysis-row-${id}`);
          if (row) row.remove();
          window.showToast("Analysis deleted.", "secondary");
        } else {
          window.showToast(data.error || "Could not delete record.", "danger");
        }
      } catch (err) {
        window.showToast("Network error while deleting.", "danger");
      }
    });
  });

  // =========================================================================
  // Results Page: Copy Summary & Extracted Text Search
  // =========================================================================
  const copySummaryBtn = document.getElementById("copySummaryBtn");
  if (copySummaryBtn) {
    copySummaryBtn.addEventListener("click", async () => {
      const target = document.getElementById("suggestedSummaryText");
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        window.showToast("Suggested summary copied to clipboard!", "success");
      } catch {
        window.showToast("Copy failed—please select and copy manually.", "warning");
      }
    });
  }

  // =========================================================================
  // Settings Page: Custom model toggle & Test Connection
  // =========================================================================
  const modelSelect = document.getElementById("openaiModelSelect");
  const customModelWrap = document.getElementById("customModelWrap");
  if (modelSelect && customModelWrap) {
    const syncCustomModel = () => {
      customModelWrap.classList.toggle("d-none", modelSelect.value !== "custom");
    };
    modelSelect.addEventListener("change", syncCustomModel);
    syncCustomModel();
  }
})();
