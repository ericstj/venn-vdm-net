namespace VennNet;

/// <summary>
/// NumPy's <c>np.random.default_rng(seed)</c>: a PCG64 generator seeded through <c>SeedSequence</c>, with the
/// <c>random</c>, <c>integers</c>, <c>choice</c> and <c>permutation</c> draws used for seeded splits.
/// </summary>
internal sealed class NumpyRandom
{
    private static readonly UInt128 Multiplier = new(2549297995355413924UL, 4865540595714422341UL);
    private UInt128 _state;
    private readonly UInt128 _increment;
    private uint _buffered;
    private bool _hasBuffered;

    public NumpyRandom(ulong seed)
    {
        uint[] words = seed == 0 ? [0] : seed <= uint.MaxValue ? [(uint)seed] : [(uint)seed, (uint)(seed >> 32)];
        uint[] state = GenerateState(MixEntropy(words), 8);
        ulong Word(int index) => state[2 * index] | (ulong)state[2 * index + 1] << 32;
        UInt128 initial = new(Word(0), Word(1));
        _increment = new UInt128(Word(2), Word(3)) << 1 | 1;
        _state = 0;
        Step();
        _state += initial;
        Step();
    }

    public ulong NextUInt64()
    {
        Step();
        int rotation = (int)(ulong)(_state >> 122);
        ulong value = (ulong)(_state >> 64) ^ (ulong)_state;
        return ulong.RotateRight(value, rotation);
    }

    public uint NextUInt32()
    {
        if (_hasBuffered)
        {
            _hasBuffered = false;
            return _buffered;
        }
        ulong next = NextUInt64();
        _hasBuffered = true;
        _buffered = (uint)(next >> 32);
        return (uint)next;
    }

    /// <summary><c>rng.random()</c>: a double in [0, 1).</summary>
    public double NextDouble() => (NextUInt64() >> 11) * (1.0 / 9007199254740992.0);

    /// <summary><c>rng.random(count)</c>.</summary>
    public double[] NextDoubles(int count)
    {
        var values = new double[count];
        for (int i = 0; i < values.Length; i++) values[i] = NextDouble();
        return values;
    }

    /// <summary><c>rng.integers(max)</c> for a positive 32-bit upper bound.</summary>
    public int NextInt32(int max)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(max);
        if (max == 1) return 0;
        uint range = (uint)max;
        ulong product = (ulong)NextUInt32() * range;
        uint low = (uint)product;
        if (low < range)
        {
            uint threshold = unchecked(0u - range) % range;
            while (low < threshold)
            {
                product = (ulong)NextUInt32() * range;
                low = (uint)product;
            }
        }
        return (int)(product >> 32);
    }

    /// <summary><c>rng.choice(population, count, replace=False)</c> with the default shuffle.</summary>
    public int[] Choice(int population, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(population);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (count > population) throw new ArgumentOutOfRangeException(nameof(count));

        if (population > 10000 && count > population / 50)
        {
            int[] values = Enumerable.Range(0, population).ToArray();
            for (int i = population - 1; i >= Math.Max(population - count, 1); i--)
            {
                int j = NextInt32(i + 1);
                (values[i], values[j]) = (values[j], values[i]);
            }
            return values[(population - count)..];
        }

        var result = new int[count];
        var selected = new HashSet<int>();
        for (int i = 0; i < count; i++)
        {
            int j = population - count + i;
            int value = NextInt32(j + 1);
            if (!selected.Add(value))
            {
                value = j;
                selected.Add(value);
            }
            result[i] = value;
        }
        for (int i = count - 1; i > 0; i--)
        {
            int j = NextInt32(i + 1);
            (result[i], result[j]) = (result[j], result[i]);
        }
        return result;
    }

    /// <summary><c>rng.permutation(count)</c>.</summary>
    public int[] Permutation(int count)
    {
        int[] values = Enumerable.Range(0, count).ToArray();
        for (int i = count - 1; i > 0; i--)
        {
            int j = (int)Interval((ulong)i);
            (values[i], values[j]) = (values[j], values[i]);
        }
        return values;
    }

    /// <summary>A uniform integer in [0, max] by masked rejection, as NumPy's <c>random_interval</c>.</summary>
    private ulong Interval(ulong max)
    {
        if (max == 0) return 0;
        ulong mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        ulong value;
        if (max <= uint.MaxValue)
            while ((value = NextUInt32() & mask) > max) { }
        else
            while ((value = NextUInt64() & mask) > max) { }
        return value;
    }

    private void Step() => _state = unchecked(_state * Multiplier + _increment);

    private const uint InitA = 0x43b0d7e5, MultA = 0x931e8875, InitB = 0x8b51f9dd, MultB = 0x58f38ded;
    private const uint MixMultL = 0xca01f9dd, MixMultR = 0x4973f715;

    private static uint[] MixEntropy(uint[] entropy)
    {
        var pool = new uint[4];
        uint hash = InitA;
        uint HashMix(uint value)
        {
            unchecked
            {
                value ^= hash;
                hash *= MultA;
                value *= hash;
                return value ^ value >> 16;
            }
        }
        static uint Mix(uint x, uint y)
        {
            uint result = unchecked(MixMultL * x - MixMultR * y);
            return result ^ result >> 16;
        }
        for (int i = 0; i < pool.Length; i++) pool[i] = HashMix(i < entropy.Length ? entropy[i] : 0);
        for (int source = 0; source < pool.Length; source++)
            for (int destination = 0; destination < pool.Length; destination++)
                if (source != destination) pool[destination] = Mix(pool[destination], HashMix(pool[source]));
        for (int source = pool.Length; source < entropy.Length; source++)
            for (int destination = 0; destination < pool.Length; destination++)
                pool[destination] = Mix(pool[destination], HashMix(entropy[source]));
        return pool;
    }

    private static uint[] GenerateState(uint[] pool, int count)
    {
        var state = new uint[count];
        uint hash = InitB;
        for (int i = 0; i < count; i++)
        {
            unchecked
            {
                uint value = pool[i % pool.Length] ^ hash;
                hash *= MultB;
                value *= hash;
                state[i] = value ^ value >> 16;
            }
        }
        return state;
    }
}
