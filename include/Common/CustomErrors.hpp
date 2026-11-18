#pragma once

#include <stdexcept>

class VerboseError: public std::exception
{
    private:
        std::string message;

    public:
        VerboseError(
            const std::string& info,
            const std::string& file,
            int line)
            :
            message(
                info
                + " at [File: " + file
                + ", line: " + std::to_string(line) + "]"
            )
        {}

        const char* what() const noexcept override
        {
            return message.c_str();
        }
};