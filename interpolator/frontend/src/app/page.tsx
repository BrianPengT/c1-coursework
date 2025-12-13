'use client';

import { useState, useRef, ChangeEvent, FormEvent } from 'react';

interface DatasetPreview {
  num_samples: number;
  num_features: number;
  feature_means: number[];
  feature_stds: number[];
  target_mean: number;
  target_std: number;
}

interface TrainingConfig {
  max_iterations: number;
  learning_rate: number;
  batch_size: number;
  hidden_depth: number;
  hidden_dim: number;
}

interface TrainingResult {
  message: string;
}

interface PredictionResult {
  prediction: number;
}

export default function Home() {
  // Upload state
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string>('');
  const [datasetPreview, setDatasetPreview] = useState<DatasetPreview | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Training state
  const [trainingConfig, setTrainingConfig] = useState<TrainingConfig>({
    max_iterations: 200,
    learning_rate: 0.001,
    batch_size: 256,
    hidden_depth: 3,
    hidden_dim: 64,
  });
  const [isTraining, setIsTraining] = useState(false);
  const [trainingResult, setTrainingResult] = useState<string>('');

  // Prediction state
  const [predictionInputs, setPredictionInputs] = useState<string[]>(['0', '0', '0', '0', '0']);
  const [predictionResult, setPredictionResult] = useState<number | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);

  // File upload handlers
  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      validateAndSetFile(file);
    }
  };

  const validateAndSetFile = (file: File) => {
    if (!file.name.endsWith('.pkl')) {
      setUploadStatus('Error: Only .pkl files are supported');
      setUploadedFile(null);
      return;
    }
    setUploadedFile(file);
    setUploadStatus(`Selected: ${file.name} (${(file.size / 1024).toFixed(2)} KB)`);
    setDatasetPreview(null);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const file = e.dataTransfer.files?.[0];
    if (file) {
      validateAndSetFile(file);
    }
  };

  const handleUpload = async () => {
    if (!uploadedFile) {
      setUploadStatus('Error: Please select a file first');
      return;
    }

    setIsUploading(true);
    setUploadStatus('Uploading...');

    try {
      const formData = new FormData();
      formData.append('file', uploadedFile);

      const response = await fetch(`/api/upload`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Upload failed');
      }

      setUploadStatus(`Success: ${data.message}`);
      
      // Display preview statistics from backend
      if (data.preview) {
        setDatasetPreview(data.preview);
      }
    } catch (error) {
      setUploadStatus(`Error: ${error instanceof Error ? error.message : 'Upload failed'}`);
      setDatasetPreview(null);
    } finally {
      setIsUploading(false);
    }
  };

  // Training handlers
  const handleTrainingConfigChange = (field: keyof TrainingConfig, value: string) => {
    setTrainingConfig((prev) => ({
      ...prev,
      [field]: field === 'learning_rate' ? parseFloat(value) : parseInt(value),
    }));
  };

  const handleTraining = async () => {
    // Validate training parameters
    const errors: string[] = [];
    
    if (trainingConfig.max_iterations < 1) {
      errors.push('Max Iterations must be ≥ 1');
    }
    if (trainingConfig.learning_rate < 1e-6 || trainingConfig.learning_rate > 1) {
      errors.push('Learning Rate must be between 1e-6 and 1');
    }
    if (trainingConfig.batch_size < 1) {
      errors.push('Batch Size must be ≥ 1');
    }
    if (trainingConfig.hidden_depth < 1) {
      errors.push('Hidden Depth must be ≥ 1');
    }
    if (trainingConfig.hidden_dim < 1) {
      errors.push('Hidden Dimension must be ≥ 1');
    }

    if (errors.length > 0) {
      setTrainingResult(`✗ Validation Error:\n${errors.join('\n')}`);
      return;
    }

    setIsTraining(true);
    setTrainingResult('Training in progress...');

    try {
      const response = await fetch(`/api/train`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(trainingConfig),
      });

      const data: TrainingResult = await response.json();

      if (!response.ok) {
        throw new Error(data.message || 'Training failed');
      }

      setTrainingResult(`✓ ${data.message}`);
    } catch (error) {
      setTrainingResult(`✗ Error: ${error instanceof Error ? error.message : 'Training failed'}`);
    } finally {
      setIsTraining(false);
    }
  };

  // Prediction handlers
  const handlePredictionInputChange = (index: number, value: string) => {
    const newInputs = [...predictionInputs];
    newInputs[index] = value;
    setPredictionInputs(newInputs);
  };

  const handlePredict = async (e: FormEvent) => {
    e.preventDefault();
    
    // Validate inputs
    const features = predictionInputs.map(input => parseFloat(input));
    if (features.some(isNaN)) {
      alert('Please enter valid numbers for all 5 features');
      return;
    }

    setIsPredicting(true);
    setPredictionResult(null);

    try {
      const response = await fetch(`/api/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ features }),
      });

      const data: PredictionResult = await response.json();

      if (!response.ok) {
        throw new Error('Prediction failed');
      }

      setPredictionResult(data.prediction);
    } catch (error) {
      alert(`Error: ${error instanceof Error ? error.message : 'Prediction failed'}`);
    } finally {
      setIsPredicting(false);
    }
  };

  const handleClearPrediction = () => {
    setPredictionInputs(['', '', '', '', '']);
    setPredictionResult(null);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 dark:from-gray-900 dark:to-gray-800 py-12 px-4">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold text-gray-900 dark:text-white mb-3">
            5D Interpolator
          </h1>
          <p className="text-lg text-gray-600 dark:text-gray-300">
            Neural network-based interpolation for 5-dimensional data
          </p>
        </div>

        <div className="grid gap-6 md:grid-cols-1 lg:grid-cols-2">
          {/* Upload Section */}
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
            <h2 className="text-2xl font-semibold text-gray-800 dark:text-white mb-4 flex items-center">
              <span className="bg-blue-500 text-white rounded-full w-8 h-8 flex items-center justify-center mr-3">1</span>
              Upload Dataset
            </h2>
            
            <div
              onDragOver={handleDragOver}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-gray-300 dark:border-gray-600 rounded-lg p-8 text-center cursor-pointer hover:border-blue-500 dark:hover:border-blue-400 transition-colors"
            >
              <div className="text-4xl mb-3">📁</div>
              <p className="text-gray-600 dark:text-gray-300 mb-2">
                Click to browse or drag and drop
              </p>
              <p className="text-sm text-gray-500 dark:text-gray-400">
                .pkl files only
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pkl"
                onChange={handleFileChange}
                className="hidden"
              />
            </div>

            {uploadStatus && (
              <div className={`mt-4 p-3 rounded ${uploadStatus.startsWith('Error') ? 'bg-red-100 dark:bg-red-900 text-red-700 dark:text-red-200' : uploadStatus.startsWith('Success') ? 'bg-green-100 dark:bg-green-900 text-green-700 dark:text-green-200' : 'bg-blue-100 dark:bg-blue-900 text-blue-700 dark:text-blue-200'}`}>
                {uploadStatus}
              </div>
            )}

            {datasetPreview && (
              <div className="mt-4 p-4 bg-gray-50 dark:bg-gray-700 rounded">
                <h3 className="font-semibold text-gray-800 dark:text-white mb-2">Dataset Statistics</h3>
                <div className="text-sm text-gray-600 dark:text-gray-300 space-y-1">
                  <p><strong>Samples (cleaned):</strong> {datasetPreview.num_samples}</p>
                  <p><strong>Features:</strong> {datasetPreview.num_features}</p>
                  <p><strong>Feature means:</strong> [{datasetPreview.feature_means.map(m => m.toFixed(3)).join(', ')}]</p>
                  <p><strong>Feature stds:</strong> [{datasetPreview.feature_stds.map(s => s.toFixed(3)).join(', ')}]</p>
                  <p><strong>Target mean:</strong> {datasetPreview.target_mean.toFixed(3)}</p>
                  <p><strong>Target std:</strong> {datasetPreview.target_std.toFixed(3)}</p>
                </div>
              </div>
            )}

            <button
              onClick={handleUpload}
              disabled={!uploadedFile || isUploading}
              className="w-full mt-4 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-400 text-white font-medium py-3 rounded-lg transition-colors"
            >
              {isUploading ? 'Uploading...' : 'Upload to Server'}
            </button>
          </div>

          {/* Training Section */}
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
            <h2 className="text-2xl font-semibold text-gray-800 dark:text-white mb-4 flex items-center">
              <span className="bg-green-500 text-white rounded-full w-8 h-8 flex items-center justify-center mr-3">2</span>
              Train Model
            </h2>

            <div className="space-y-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                  Max Iterations <span className="text-xs text-gray-500 dark:text-gray-400">(≥ 1)</span>
                </label>
                <input
                  type="number"
                  value={trainingConfig.max_iterations}
                  onChange={(e) => handleTrainingConfigChange('max_iterations', e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                  min="1"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                  Learning Rate <span className="text-xs text-gray-500 dark:text-gray-400">(1e-6 to 1)</span>
                </label>
                <input
                  type="number"
                  step="0.0001"
                  value={trainingConfig.learning_rate}
                  onChange={(e) => handleTrainingConfigChange('learning_rate', e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                  min="0.000001"
                  max="1"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                  Batch Size <span className="text-xs text-gray-500 dark:text-gray-400">(≥ 1)</span>
                </label>
                <input
                  type="number"
                  value={trainingConfig.batch_size}
                  onChange={(e) => handleTrainingConfigChange('batch_size', e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                  min="1"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                  Hidden Depth <span className="text-xs text-gray-500 dark:text-gray-400">(≥ 1 layers)</span>
                </label>
                <input
                  type="number"
                  value={trainingConfig.hidden_depth}
                  onChange={(e) => handleTrainingConfigChange('hidden_depth', e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                  min="1"
                />
              </div>

              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                  Hidden Dimension <span className="text-xs text-gray-500 dark:text-gray-400">(≥ 1 neurons)</span>
                </label>
                <input
                  type="number"
                  value={trainingConfig.hidden_dim}
                  onChange={(e) => handleTrainingConfigChange('hidden_dim', e.target.value)}
                  className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                  min="1"
                />
              </div>
            </div>

            {trainingResult && (
              <div className={`mt-4 p-3 rounded ${trainingResult.startsWith('✗') ? 'bg-red-100 dark:bg-red-900 text-red-700 dark:text-red-200' : 'bg-green-100 dark:bg-green-900 text-green-700 dark:text-green-200'}`}>
                <pre className="whitespace-pre-wrap font-sans">{trainingResult}</pre>
              </div>
            )}

            <button
              onClick={handleTraining}
              disabled={isTraining}
              className="w-full mt-4 bg-green-600 hover:bg-green-700 disabled:bg-gray-400 text-white font-medium py-3 rounded-lg transition-colors"
            >
              {isTraining ? 'Training...' : 'Start Training'}
            </button>
          </div>

          {/* Prediction Section - Full Width */}
          <div className="lg:col-span-2 bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6">
            <h2 className="text-2xl font-semibold text-gray-800 dark:text-white mb-4 flex items-center">
              <span className="bg-purple-500 text-white rounded-full w-8 h-8 flex items-center justify-center mr-3">3</span>
              Make Prediction
            </h2>

            <form onSubmit={handlePredict} className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-5 gap-4">
                {[0, 1, 2, 3, 4].map((index) => (
                  <div key={index}>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                      Feature {index + 1}
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={predictionInputs[index]}
                      onChange={(e) => handlePredictionInputChange(index, e.target.value)}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
                      placeholder={`x${index + 1}`}
                      required
                    />
                  </div>
                ))}
              </div>

              {predictionResult !== null && (
                <div className="p-4 bg-purple-50 dark:bg-purple-900 rounded-lg">
                  <h3 className="font-semibold text-gray-800 dark:text-white mb-2">Prediction Result</h3>
                  <p className="text-2xl font-bold text-purple-700 dark:text-purple-300">
                    {predictionResult.toFixed(6)}
                  </p>
                </div>
              )}

              <div className="flex gap-3">
                <button
                  type="submit"
                  disabled={isPredicting}
                  className="flex-1 bg-purple-600 hover:bg-purple-700 disabled:bg-gray-400 text-white font-medium py-3 rounded-lg transition-colors"
                >
                  {isPredicting ? 'Predicting...' : 'Predict'}
                </button>
                <button
                  type="button"
                  onClick={handleClearPrediction}
                  className="px-6 bg-gray-500 hover:bg-gray-600 text-white font-medium py-3 rounded-lg transition-colors"
                >
                  Clear
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
