#include "benchmark.h"
#include "matrix.h"
#include "sapi.h"
#include "tests.h"

/**
 * LED Mapping:
 * LED2 -> RED (Self-test failure)
 * LED3 -> GREEN (Done)
 */
#define DOT_LED_FAIL LED2
#define DOT_LED_DONE LED3

#define MATRIX_SIZE 50

// --- Static Matrix Definitions using Bank placement ---
DEFINE_MATRIX(matrix_a, MATRIX_SIZE, MATRIX_SIZE, SRAM_BANK_A);
DEFINE_MATRIX(matrix_b, MATRIX_SIZE, MATRIX_SIZE, SRAM_BANK_B);
DEFINE_MATRIX(matrix_c, MATRIX_SIZE, MATRIX_SIZE, SRAM_BANK_C);

/**
 * Simple Linear Congruential Generator (LCG) for pseudo-random numbers
 * without standard library dependencies.
 */
static uint32_t next_rand = 1;
uint32_t pseudo_rand(void) {
    next_rand = next_rand * 1103515245 + 12345;
    return (uint32_t)(next_rand / 65536) % 32768;
}

/**
 * Helper to log integers over UART
 */
void log_uint32(uint32_t value) {
    char buffer[11];
    char* ptr = &buffer[10];
    *ptr = '\0';
    if (value == 0) {
        *(--ptr) = '0';
    } else {
        while (value > 0) {
            *(--ptr) = (value % 10) + '0';
            value /= 10;
        }
    }
    uartWriteString(UART_USB, ptr);
}

int main(void) {
    // 1. Initialize Board, UART and Benchmark
    boardConfig();
    uartConfig(UART_USB, 115200);
    benchmark_init();

    // 2. Run on-target self-tests (validates the CMSIS-DSP path on hardware)
    if (!run_unit_tests()) {
        uartWriteString(UART_USB, "Unit tests FAILED\r\n");
        gpioWrite(DOT_LED_FAIL, ON);
        while (1) {
        }
    }
    uartWriteString(UART_USB, "Unit tests passed\r\n");

    uartWriteString(UART_USB, "\r\n--- dot Matrix Stress Test: 50x50 ---\r\n");

    // 3. Initialize input matrices with Random Values using our LCG
    for (int i = 0; i < MATRIX_SIZE * MATRIX_SIZE; i++) {
        matrix_a.data[i] = (float)(pseudo_rand() % 100) / 10.0f;
        matrix_b.data[i] = (float)(pseudo_rand() % 100) / 10.0f;
    }

    // 4. Perform Multiplication with Benchmarking
    uartWriteString(UART_USB, "Calculating 50x50 Multiplication (125k ops)...\r\n");
    benchmark_start();
    matrix_multiply(&matrix_a, &matrix_b, &matrix_c);
    uint32_t total_cycles = benchmark_stop();

    // 5. Output Performance Results
    uartWriteString(UART_USB, "Calculation Finished!\r\n");
    uartWriteString(UART_USB, "Total Clock Cycles: ");
    log_uint32(total_cycles);
    uartWriteString(UART_USB, "\r\n");

    // Verify a sample result
    uartWriteString(UART_USB, "Result[0][0] (Whole part): ");
    log_uint32((uint32_t)matrix_c.data[0]);
    uartWriteString(UART_USB, "\r\n");

    // 6. Success Loop
    while (1) {
        gpioToggle(DOT_LED_DONE);
        delay(500);
    }

    return 0;
}
