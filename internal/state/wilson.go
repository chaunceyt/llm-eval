package state

import "math"

// wilsonZ is the normal deviate for a 95% interval.
const wilsonZ = 1.96

// WilsonInterval is the Wilson score confidence interval for a proportion:
// correct successes out of total trials.
func WilsonInterval(correct, total int) (lower, upper float64) {
	if total == 0 {
		return 0.0, 1.0
	}
	p := float64(correct) / float64(total)
	z := wilsonZ
	z2 := z * z / float64(total)
	center := (p + z2/2) / (1 + z2)
	margin := z * math.Sqrt((p*(1-p)+z2/4)/float64(total)) / (1 + z2)
	return center - margin, center + margin
}
