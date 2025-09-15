document.addEventListener('DOMContentLoaded', function() {
    // Fetch feature information and populate the form
    fetch('/api/features')
        .then(response => response.json())
        .then(data => {
            const formGrid = document.querySelector('.form-grid');
            
            // Create input fields for each feature
            data.features.forEach(feature => {
                const description = data.feature_descriptions[feature];
                
                const formGroup = document.createElement('div');
                formGroup.className = 'form-group';
                
                formGroup.innerHTML = `
                    <label for="${feature}">${formatFeatureName(feature)}</label>
                    <input type="number" step="0.01" id="${feature}" name="${feature}" required>
                    <div class="description">${description}</div>
                `;
                
                formGrid.appendChild(formGroup);
            });
        })
        .catch(error => {
            console.error('Error fetching features:', error);
            showError('Failed to load the prediction form. Please try again later.');
        });
    
    // Handle form submission
    const form = document.getElementById('predictionForm');
    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Hide any previous results or errors
        hideError();
        hideResult();
        
        // Collect form data
        const formData = {};
        const inputs = form.querySelectorAll('input[type="number"]');
        inputs.forEach(input => {
            formData[input.name] = parseFloat(input.value);
        });
        
        try {
            // Send prediction request
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });
            
            const data = await response.json();
            
            if (data.status === 'success') {
                showResult(data.prediction);
            } else {
                showError(data.error || 'Failed to get prediction');
            }
        } catch (error) {
            console.error('Error:', error);
            showError('Failed to get prediction. Please try again.');
        }
    });
});

function formatFeatureName(feature) {
    return feature
        .split('_')
        .map(word => word.charAt(0).toUpperCase() + word.slice(1))
        .join(' ');
}

function showResult(prediction) {
    const resultDiv = document.querySelector('.result');
    const priceElement = resultDiv.querySelector('.predicted-price');
    
    // Format the price with commas and 2 decimal places
    const formattedPrice = prediction.toLocaleString('en-US', {
        style: 'currency',
        currency: 'USD',
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    });
    
    priceElement.textContent = formattedPrice + 'k';
    resultDiv.classList.add('show');
}

function hideResult() {
    const resultDiv = document.querySelector('.result');
    resultDiv.classList.remove('show');
}

function showError(message) {
    const errorDiv = document.querySelector('.error-message');
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
}

function hideError() {
    const errorDiv = document.querySelector('.error-message');
    errorDiv.style.display = 'none';
}