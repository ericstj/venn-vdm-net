using System.Numerics.Tensors;

namespace VennNet;

/// <summary>Optimizer for the bilinear outcome head's matrix weights.</summary>
public enum OutcomeTrainingOptimizer
{
    /// <summary>Use AdamW for all parameters.</summary>
    AdamW,
    /// <summary>Use experimental Muon updates for matrices and AdamW for the scalar bias.</summary>
    Muon,
}

internal sealed class MuonMatrix(int rows, int columns)
{
    private readonly double[] _momentum = new double[checked(rows * columns)];
    private readonly double[] _update = new double[checked(rows * columns)];
    private readonly double[] _next = new double[checked(rows * columns)];
    private readonly double[] _gram = new double[Math.Min(rows, columns) * Math.Min(rows, columns)];
    private readonly double[] _polynomial = new double[Math.Min(rows, columns) * Math.Min(rows, columns)];

    internal static double? Validate(OutcomeTrainingOptimizer optimizer, double learningRate, double? muonLearningRate)
        => optimizer switch
        {
            OutcomeTrainingOptimizer.AdamW when muonLearningRate is null => null,
            OutcomeTrainingOptimizer.AdamW => throw new ArgumentException("Muon learning rate requires the Muon optimizer.", nameof(muonLearningRate)),
            OutcomeTrainingOptimizer.Muon when muonLearningRate is null => learningRate,
            OutcomeTrainingOptimizer.Muon when double.IsFinite(muonLearningRate.Value) && muonLearningRate.Value > 0 => muonLearningRate,
            OutcomeTrainingOptimizer.Muon => throw new ArgumentOutOfRangeException(nameof(muonLearningRate)),
            _ => throw new ArgumentOutOfRangeException(nameof(optimizer)),
        };

    internal void Step(Span<double> parameters, ReadOnlySpan<double> gradient, double gradientScale,
        double learningRate, double weightDecay)
    {
        bool transpose = rows > columns;
        int height = Math.Min(rows, columns), width = Math.Max(rows, columns);
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
            {
                int i = row * columns + column;
                double g = gradient[i] * gradientScale;
                _momentum[i] = 0.95 * _momentum[i] + 0.05 * g;
                _update[transpose ? column * width + row : i] = 0.05 * g + 0.95 * _momentum[i];
            }

        // Muon's quintic Newton-Schulz iteration works on the smaller Gram matrix.
        TensorPrimitives.Divide(_update, Math.Max(TensorPrimitives.Norm<double>(_update), 1e-7), _update);
        double[] current = _update, next = _next;
        for (int step = 0; step < 5; step++)
        {
            for (int row = 0; row < height; row++)
                for (int column = 0; column <= row; column++)
                    _gram[row * height + column] = _gram[column * height + row] =
                        TensorPrimitives.Dot(current.AsSpan(row * width, width), current.AsSpan(column * width, width));
            for (int row = 0; row < height; row++)
                for (int column = 0; column < height; column++)
                    _polynomial[row * height + column] = -4.775 * _gram[row * height + column] + 2.0315 *
                        TensorPrimitives.Dot(_gram.AsSpan(row * height, height), _gram.AsSpan(column * height, height));
            TensorPrimitives.Multiply(current, 3.4445, next);
            for (int row = 0; row < height; row++)
                for (int column = 0; column < height; column++)
                    TensorPrimitives.MultiplyAdd(current.AsSpan(column * width, width), _polynomial[row * height + column],
                        next.AsSpan(row * width, width), next.AsSpan(row * width, width));
            (current, next) = (next, current);
        }

        double scale = learningRate * Math.Sqrt(Math.Max(1, (double)rows / columns));
        double decay = 1 - learningRate * weightDecay;
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
            {
                int i = row * columns + column;
                parameters[i] = decay * parameters[i] - scale * current[transpose ? column * width + row : i];
            }
    }
}
