#include <luisa/luisa-compute.h>

#include <cstdio>
#include <vector>

using namespace luisa;
using namespace luisa::compute;

int main(int argc, char **argv)
{
    constexpr unsigned count = 1024u;

    Context context{argv[0]};
    Device device = context.create_device("vk");
    Stream stream = device.create_stream();

    auto buffer = device.create_buffer<float>(count);

    Kernel1D square = [](BufferFloat output)
    {
        UInt i = dispatch_id().x;
        Float x = cast<float>(i);
        output->write(i, x * x);
    };

    auto shader = device.compile(square);
    std::vector<float> result(count);

    stream << shader(buffer).dispatch(count)
           << buffer.copy_to(result.data())
           << synchronize();

    for (unsigned i = 0; i < count; ++i)
    {
        const float expected = static_cast<float>(i) * static_cast<float>(i);
        if (result[i] != expected)
        {
            std::fprintf(stderr, "Mismatch at %u: expected %.0f, got %.0f\n",
                         i, expected, result[i]);
            return 1;
        }
    }

    std::printf("Vulkan compute OK: %u values, last = %.0f\n",
                count, result.back());
    return 0;
}
