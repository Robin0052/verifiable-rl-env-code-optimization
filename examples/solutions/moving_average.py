def moving_average(nums, window):
    if window <= 0 or window > len(nums):
        return []
    total = sum(nums[:window])
    result = [total / window]
    for i in range(window, len(nums)):
        total += nums[i] - nums[i - window]
        result.append(total / window)
    return result
