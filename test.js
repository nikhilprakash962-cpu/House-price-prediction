    const metricsData = JSON.parse('{{ metrics | tojson | safe }}');

    const featImp = metricsData.feature_importance;
    const corr = metricsData.correlation;
    const actual = metricsData.actual_sample;
    const pred = metricsData.pred_sample;
    const accuracy = metricsData.accuracy;
    // Circle animation
    window.addEventListener('load', function () {
      const circle = document.getElementById('circleAnim');
      const circumference = 2 * Math.PI * 70;
      const offset = circumference * (1 - metricsData.accuracy / 100);
      setTimeout(function () { circle.style.strokeDashoffset = offset; }, 300);
    });

    // Chart defaults
    Chart.defaults.color = 'rgba(255,255,255,0.55)';
    Chart.defaults.borderColor = 'rgba(255,255,255,0.06)';
    const gradColors = ['#667eea', '#764ba2', '#a78bfa', '#f093fb', '#56c0f5', '#50fa7b', '#ffb86c', '#ff79c6', '#bd93f9', '#8be9fd'];

    // Feature Importance chart
    new Chart(document.getElementById('featImpChart'), {
      type: 'bar',
      data: {
        labels: Object.keys(metricsData.featImp),
        datasets: [{ label: 'Importance (%)', data: Object.values(metricsData.featImp), backgroundColor: gradColors, borderRadius: 6, borderWidth: 0 }]
      },
      options: {
        indexAxis: 'y', responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: 'rgba(255,255,255,0.5)' } },
          y: { grid: { display: false }, ticks: { color: 'rgba(255,255,255,0.7)', font: { size: 11 } } }
        }
      }
    });

    // Correlation chart
    const corrVals = Object.values(metricsData.correlation);

    new Chart(document.getElementById('corrChart'), {
      type: 'bar',
      data: {
        labels: Object.keys(metricsData.correlation),
        datasets: [{
          label: 'Correlation',
          data: corrVals,
          backgroundColor: corrVals.map(function (v) {
            return v > 0 ? 'rgba(102,126,234,0.7)' : 'rgba(240,147,251,0.7)';
          }),
          borderRadius: 6,
          borderWidth: 0
        }]
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: {
            grid: { display: false },
            ticks: {
              color: 'rgba(255,255,255,0.6)',
              font: { size: 10 },
              maxRotation: 45
            }
          },
          y: {
            grid: { color: 'rgba(255,255,255,0.05)' },
            ticks: { color: 'rgba(255,255,255,0.5)' },
            min: -1,
            max: 1
          }
        }
      }
    });

    // Actual vs Predicted chart
    new Chart(document.getElementById('predChart'), {
      type: 'line',
      data: {
        labels: metricsData.actual_sample.map(function (_, i) {
          return 'House ' + (i + 1);
        }),
        datasets: [
          {
            label: 'Actual Price',
            data: metricsData.actual_sample,
            borderColor: '#667eea',
            backgroundColor: 'rgba(102,126,234,0.1)',
            pointBackgroundColor: '#667eea',
            pointRadius: 5,
            tension: 0.3,
            fill: false
          },
          {
            label: 'Predicted Price',
            data: metricsData.pred_sample,
            borderColor: '#f093fb',
            backgroundColor: 'rgba(240,147,251,0.1)',
            pointBackgroundColor: '#f093fb',
            pointRadius: 5,
            borderDash: [5, 4],
            tension: 0.3,
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        plugins: {
          legend: { labels: { color: 'rgba(255,255,255,0.7)' } }
        },
        scales: {
          x: {
            grid: { color: 'rgba(255,255,255,0.04)' },
            ticks: { color: 'rgba(255,255,255,0.4)', maxRotation: 45 }
          },
          y: {
            grid: { color: 'rgba(255,255,255,0.04)' },
            ticks: {
              color: 'rgba(255,255,255,0.5)',
              callback: function (v) {
                return '$' + (v / 1000).toFixed(0) + 'k';
              }
            }
          }
        }
      }
    });

    // Smooth nav scroll
    document.querySelectorAll('.nav-item').forEach(function (item) {
      item.addEventListener('click', function (e) {
        const href = this.getAttribute('href');
        if (href && href.startsWith('#')) {
          e.preventDefault();
          document.querySelectorAll('.nav-item').forEach(function (n) { n.classList.remove('active'); });
          this.classList.add('active');
          document.querySelector(href).scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
    });
