using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VennNet;

/// <summary>A float weight matrix packed into SIMD-width column panels for <c>inputs · weightsᵀ</c>.</summary>
internal sealed class PackedMatrix
{
    private readonly float[] _panels;

    /// <summary>
    /// Pack columns <c>[offset, offset + depth)</c> of a row-major <c>[rows x stride]</c> weight matrix,
    /// zero-padding the rows to a multiple of <see cref="Width"/>.
    /// </summary>
    public PackedMatrix(ReadOnlySpan<float> weights, int rows, int stride, int offset, int depth)
    {
        Rows = (rows + Width - 1) / Width * Width;
        Depth = depth;
        _panels = new float[Rows * depth];
        for (int panel = 0; panel < Rows / Width; panel++)
            for (int k = 0; k < depth; k++)
                for (int column = 0; column < Width && panel * Width + column < rows; column++)
                    _panels[(panel * depth + k) * Width + column] = weights[(panel * Width + column) * stride + offset + k];
    }

    /// <summary>The panel width: two SIMD vectors.</summary>
    public static int Width => 2 * Vector<float>.Count;

    /// <summary>The padded number of weight rows, which is the output row stride.</summary>
    public int Rows { get; }

    public int Depth { get; }

    /// <summary>The number of <see cref="Width"/>-column panels.</summary>
    public int Panels => Rows / Width;

    /// <summary>Compute <c>outputs[count x Rows] = inputs[count x Depth] · weightsᵀ</c>.</summary>
    public void Multiply(ReadOnlySpan<float> inputs, int count, Span<float> outputs)
        => Multiply(inputs, count, outputs, 0, Panels);

    /// <summary>Compute the output columns of panels <c>[firstPanel, endPanel)</c>.</summary>
    public void Multiply(ReadOnlySpan<float> inputs, int count, Span<float> outputs, int firstPanel, int endPanel)
    {
        if (inputs.Length < count * Depth || outputs.Length < count * Rows)
            throw new ArgumentException("Buffers are too small for the requested rows.");
        if ((uint)firstPanel > (uint)endPanel || endPanel > Panels)
            throw new ArgumentOutOfRangeException(nameof(endPanel));
        int panels = endPanel;
        int quads = count / 4 * 4;
        ref float input = ref MemoryMarshal.GetReference(inputs);
        ref float output = ref MemoryMarshal.GetReference(outputs);
        ref float weights = ref MemoryMarshal.GetArrayDataReference(_panels);
        for (int panel = firstPanel; panel < panels; panel++)
        {
            ref float panelStart = ref Unsafe.Add(ref weights, panel * Depth * Width);
            for (int row = 0; row < quads; row += 4)
                Kernel4(ref Unsafe.Add(ref input, row * Depth), Depth, ref panelStart,
                    ref Unsafe.Add(ref output, row * Rows + panel * Width), Rows);
        }
        for (int row = quads; row < count; row++)
        {
            ref float source = ref Unsafe.Add(ref input, row * Depth);
            ref float destination = ref Unsafe.Add(ref output, row * Rows);
            int panel = firstPanel;
            for (; panel + 4 <= panels; panel += 4)
                Kernel1x4(ref source, Depth, ref Unsafe.Add(ref weights, panel * Depth * Width),
                    Depth * Width, ref Unsafe.Add(ref destination, panel * Width));
            for (; panel < panels; panel++)
                Kernel1(ref source, Depth, ref Unsafe.Add(ref weights, panel * Depth * Width),
                    ref Unsafe.Add(ref destination, panel * Width));
        }
    }

    private static void Kernel4(ref float a, int depth, ref float w, ref float c, int stride)
    {
        int n = Vector<float>.Count;
        ref float a1 = ref Unsafe.Add(ref a, depth);
        ref float a2 = ref Unsafe.Add(ref a, 2 * depth);
        ref float a3 = ref Unsafe.Add(ref a, 3 * depth);
        Vector<float> c00 = default, c01 = default, c10 = default, c11 = default;
        Vector<float> c20 = default, c21 = default, c30 = default, c31 = default;
        for (int k = 0; k < depth; k++)
        {
            Vector<float> w0 = Vector.LoadUnsafe(ref w, (nuint)(2 * k * n));
            Vector<float> w1 = Vector.LoadUnsafe(ref w, (nuint)((2 * k + 1) * n));
            var b = new Vector<float>(Unsafe.Add(ref a, k));
            c00 = Vector.MultiplyAddEstimate(b, w0, c00);
            c01 = Vector.MultiplyAddEstimate(b, w1, c01);
            b = new Vector<float>(Unsafe.Add(ref a1, k));
            c10 = Vector.MultiplyAddEstimate(b, w0, c10);
            c11 = Vector.MultiplyAddEstimate(b, w1, c11);
            b = new Vector<float>(Unsafe.Add(ref a2, k));
            c20 = Vector.MultiplyAddEstimate(b, w0, c20);
            c21 = Vector.MultiplyAddEstimate(b, w1, c21);
            b = new Vector<float>(Unsafe.Add(ref a3, k));
            c30 = Vector.MultiplyAddEstimate(b, w0, c30);
            c31 = Vector.MultiplyAddEstimate(b, w1, c31);
        }
        c00.StoreUnsafe(ref c);
        c01.StoreUnsafe(ref c, (nuint)n);
        c10.StoreUnsafe(ref c, (nuint)stride);
        c11.StoreUnsafe(ref c, (nuint)(stride + n));
        c20.StoreUnsafe(ref c, (nuint)(2 * stride));
        c21.StoreUnsafe(ref c, (nuint)(2 * stride + n));
        c30.StoreUnsafe(ref c, (nuint)(3 * stride));
        c31.StoreUnsafe(ref c, (nuint)(3 * stride + n));
    }

    private static void Kernel1x4(ref float a, int depth, ref float w, int panelSize, ref float c)
    {
        int n = Vector<float>.Count;
        ref float w1 = ref Unsafe.Add(ref w, panelSize);
        ref float w2 = ref Unsafe.Add(ref w, 2 * panelSize);
        ref float w3 = ref Unsafe.Add(ref w, 3 * panelSize);
        Vector<float> c00 = default, c01 = default, c10 = default, c11 = default;
        Vector<float> c20 = default, c21 = default, c30 = default, c31 = default;
        for (int k = 0; k < depth; k++)
        {
            var b = new Vector<float>(Unsafe.Add(ref a, k));
            nuint first = (nuint)(2 * k * n), second = (nuint)((2 * k + 1) * n);
            c00 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w, first), c00);
            c01 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w, second), c01);
            c10 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w1, first), c10);
            c11 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w1, second), c11);
            c20 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w2, first), c20);
            c21 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w2, second), c21);
            c30 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w3, first), c30);
            c31 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w3, second), c31);
        }
        c00.StoreUnsafe(ref c);
        c01.StoreUnsafe(ref c, (nuint)n);
        c10.StoreUnsafe(ref c, (nuint)(2 * n));
        c11.StoreUnsafe(ref c, (nuint)(3 * n));
        c20.StoreUnsafe(ref c, (nuint)(4 * n));
        c21.StoreUnsafe(ref c, (nuint)(5 * n));
        c30.StoreUnsafe(ref c, (nuint)(6 * n));
        c31.StoreUnsafe(ref c, (nuint)(7 * n));
    }

    private static void Kernel1(ref float a, int depth, ref float w, ref float c)
    {
        int n = Vector<float>.Count;
        Vector<float> c0 = default, c1 = default;
        for (int k = 0; k < depth; k++)
        {
            var b = new Vector<float>(Unsafe.Add(ref a, k));
            c0 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w, (nuint)(2 * k * n)), c0);
            c1 = Vector.MultiplyAddEstimate(b, Vector.LoadUnsafe(ref w, (nuint)((2 * k + 1) * n)), c1);
        }
        c0.StoreUnsafe(ref c);
        c1.StoreUnsafe(ref c, (nuint)n);
    }
}
