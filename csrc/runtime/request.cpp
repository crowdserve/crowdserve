#include "request.hpp"

namespace crowdserve {
std::size_t blocks_for_tokens(std::size_t num_tokens, std::size_t block_size) {
    return (num_tokens + block_size - 1) / block_size;
}

}
